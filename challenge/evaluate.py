"""Run a budgeted discovery path, then rebuild and score its offers independently."""

from __future__ import annotations

import math
import statistics as st
from dataclasses import asdict
from functools import lru_cache

from atlas.archive import load_panel
from atlas.checks import equivalent, validate_accounting
from atlas.core import OPS
from atlas.experiment import SOURCE, point
from atlas.policy import Prior, arms
from atlas.simulator import DESIGN, load_tasks
from followup.evaluate import archive, check_run

from .chooser import CAPS, OFFER, Observation, paired_score, propose

MODE = "budgeted"


@lru_cache(maxsize=1)
def mean_build_s():
    return st.fmean(row["compile_s"] for row in load_panel(SOURCE)["rows"])


def run(sc, plan):
    tasks = load_tasks("test")
    source, startup = archive()
    prior = Prior(source, sc.device)
    setup = {
        t.id: sum(sc.compile_seconds(t, k, "setup") for k in ("vendor", "compiled")) for t in tasks
    }
    spent = {}

    def buy(task, arm):
        if (task.id, arm.code) in spent:
            raise ValueError("cannot reuse a purchase")
        _, event = sc.observe(task, arm)
        spent[task.id, arm.code] = event
        value = paired_score(event["timing_us"]) if not event["failed"] else None
        return Observation(arm.id, event["gpu_seconds"], value)

    allocation = propose(
        tasks, prior, plan, buy, setup_s=math.fsum(setup.values()), mean_build_s=mean_build_s()
    )
    # No admission/score data or actual admission costs are available above.
    families = []
    for op in OPS:
        prep = {}
        histories = []
        reports = []
        for t in tasks:
            if t.op != op:
                continue
            name = t.id
            prep[name] = cost = setup[name]
            space = {a.code: a for a in arms(t)}
            history = []
            gates = []
            for stage, cap in enumerate(CAPS):
                for seq, p in enumerate(allocation["path"]):
                    if p["task"] != name or p["checkpoint"] != cap:
                        continue
                    trial = spent.pop((name, p["code"]))
                    trial.update(
                        sequence=seq,
                        worker=0,
                        round=cap,
                        action=p["action"],
                        reason="local expected improvement",
                        estimate=p["estimate"],
                    )
                    history.append(trial)
                    cost += trial["gpu_seconds"]
                valid = [e for e in history if not e["failed"]]
                best = max(valid, key=lambda e: e["estimate"], default=None)
                offered = best["code"] if best and best["estimate"] > OFFER else None
                equivalent(offered, allocation["checkpoints"][stage]["offers"][name])
                selected = False
                speed = 1.0
                if offered is not None:
                    result = sc.finalist(t, space[offered], cap)
                    result["checkpoint"] = cap
                    cost += result["gpu_seconds"]
                    gates.append(result)
                    if result["accepted"]:
                        selected, speed = True, result["speed"]
                if (
                    len(history) > cap
                    or cost > DESIGN["simulation"]["gpu_seconds_per_task_caps"][stage]
                ):
                    raise ValueError("outside task budget")
                reports.append(
                    dict(
                        task=name,
                        op=op,
                        category=t.category,
                        split=t.split,
                        checkpoint=cap,
                        attempts=len(history),
                        failures=len(history) - len(valid),
                        gpu_seconds=cost,
                        stopped=None
                        if len(history) == cap
                        else allocation["checkpoints"][stage]["stopped"],
                        accepted=selected,
                        discovery_pick=best["code"] if best else None,
                        offered=offered,
                        winner=offered if selected else "incumbent",
                        speed=speed,
                    )
                )
            histories.append(dict(task=name, history=history, confirmations=gates))
        families.append(
            dict(op=op, mode=MODE, preparation=prep, requests=[], tasks=histories, reports=reports)
        )
    if spent:
        raise ValueError("orphan purchase")
    result = dict(
        kind="simulation",
        seed=sc.seed,
        device=sc.name,
        policy=MODE,
        source_s=startup,
        probes=[],
        families=families,
        plan=asdict(plan),
        allocation=allocation,
    )
    verify(result)
    return result


def verify(result):
    if (
        result["policy"] != MODE
        or result["probes"]
        or any(f["requests"] for f in result["families"])
    ):
        raise ValueError("invalid policy identity or auxiliary purchase")
    validate_accounting(result)
    check_run(result)
    for stage, cap in enumerate(CAPS):
        summary = point(result, cap)
        record = result["allocation"]["checkpoints"][stage]
        if summary["attempts"] != record["spent"] or summary["tokens"] != 0:
            raise ValueError("accounting changed")
        confirmed = math.fsum(
            c["gpu_seconds"]
            for f in result["families"]
            for t in f["tasks"]
            for c in t["confirmations"]
            if c["checkpoint"] <= cap
        )
        equivalent(record["known_s"] + confirmed, summary["gpu_seconds"])
    for f in result["families"]:
        for t in f["tasks"]:
            for event in t["history"]:
                value = None if event["failed"] else paired_score(event["timing_us"])
                equivalent(value, event["estimate"])
