"""Evaluate a complete allocation path using the frozen admission and cost logic."""

from __future__ import annotations

import math
from dataclasses import asdict
from functools import lru_cache

from atlas.archive import load_panel
from atlas.checks import equivalent, validate_accounting
from atlas.core import OPS
from atlas.experiment import SOURCE, flatten, point, source_cost
from atlas.policy import Prior, arms
from atlas.search import CAPS, calibrate
from atlas.simulator import DESIGN, load_tasks, source_labels
from followup.allocation import Plan, propose


@lru_cache(maxsize=1)
def archive():
    source = load_panel(SOURCE)
    return source_labels(source), source_cost(source)


def allocate(scenario, plan: Plan):
    labels, upfront = archive()
    prior = Prior(labels, scenario.device)
    probes, fees = calibrate(scenario, prior, "atlas")
    tasks = load_tasks("test")
    observed = {}

    def measure(task, arm):
        key = (task.id, arm.code)
        if key in observed:
            raise ValueError("repeated observation")
        answer, event = scenario.observe(task, arm)
        observed[key] = event
        return answer

    allocation = propose(tasks, prior, probes, plan, measure)
    families = []
    for op in OPS:
        preparation = {}
        rows = []
        histories = []
        for task in tasks:
            if task.op != op:
                continue
            name = task.id
            charged = preparation[name] = sum(
                scenario.compile_seconds(task, ref, "setup") for ref in ("vendor", "compiled")
            )
            variants = {a.code: a for a in arms(task)}
            history, confirmations = [], []
            for stage, cap in enumerate(CAPS):
                limit = DESIGN["simulation"]["gpu_seconds_per_task_caps"][stage]
                for serial, decision in enumerate(allocation["path"]):
                    if decision["task"] != name or decision["checkpoint"] != cap:
                        continue
                    if charged + 10.1 > limit:
                        raise ValueError("insufficient confirmation reserve")
                    event = observed.pop((name, decision["code"]))
                    event.update(
                        action=decision["action"],
                        round=cap,
                        worker=0,
                        reason="shared expected improvement",
                        sequence=serial,
                    )
                    charged += event["gpu_seconds"]
                    history.append(event)
                good = [h for h in history if not h["failed"]]
                best = max(good, key=lambda e: e["gain"], default=None)
                offered = best["code"] if best and best["gain"] > 1.0 else None
                valid = False
                ratio = 1.0
                if offered:
                    result = scenario.finalist(task, variants[offered], cap)
                    result["checkpoint"] = cap
                    confirmations.append(result)
                    charged += result["gpu_seconds"]
                    if result["accepted"]:
                        ratio = result["speed"]
                        valid = True
                if len(history) > cap or charged > limit:
                    raise ValueError("over budget")
                rows.append(
                    dict(
                        task=name,
                        op=op,
                        category=task.category,
                        split=task.split,
                        checkpoint=cap,
                        attempts=len(history),
                        failures=len(history) - len(good),
                        gpu_seconds=charged,
                        stopped=None
                        if len(history) == cap
                        else ("pooled allocation" if offered else "discard"),
                        accepted=valid,
                        discovery_pick=best["code"] if best else None,
                        offered=offered,
                        winner=offered if valid else "incumbent",
                        speed=ratio,
                    )
                )
            histories.append(dict(task=name, history=history, confirmations=confirmations))
        families.append(
            dict(
                op=op,
                mode="allocation",
                preparation=preparation,
                requests=[],
                tasks=histories,
                reports=rows,
            )
        )
    if observed:
        raise ValueError("unbilled observation")
    run = dict(
        kind="simulation",
        seed=scenario.seed,
        device=scenario.name,
        policy="allocation",
        source_s=upfront,
        probes=fees,
        families=families,
        plan=asdict(plan),
        allocation=allocation,
    )
    validate_accounting(run)
    for stage, cap in enumerate(CAPS):
        record = point(run, cap)
        if record["attempts"] != allocation["checkpoints"][stage]["spent"] + len(fees):
            raise ValueError("missing trial")
    return run


def first_charge(run, cap):
    """Cost to serve the first task at this cap if that task is confirmed first.

    The allocator uses cross-task feedback. Pay for the entire suite discovery
    prefix, all earlier confirmations, and confirmation of the first task.
    """
    rows = flatten(run, cap)
    first = rows[0]["task"]
    all_bills = point(run, cap)
    deferred = sum(
        event["gpu_seconds"]
        for f in run["families"]
        for t in f["tasks"]
        for event in t["confirmations"]
        if t["task"] != first and event["checkpoint"] == cap
    )
    cost = all_bills["gpu_seconds"] - deferred
    if not math.isfinite(cost) or cost < rows[0]["gpu_seconds"] - 1e-8:
        raise ValueError("invalid cross-task attribution")
    return dict(first_task=first, marginal=cost, cold=cost + run["source_s"])


def check_run(run):
    """Verify the ordering, including every failed observation, against the trace."""
    validate_accounting(run)
    decisions = run["allocation"]["path"]
    ordered = sorted(
        (e for f in run["families"] for t in f["tasks"] for e in t["history"]),
        key=lambda e: e["sequence"],
    )
    for n, (decision, e) in enumerate(zip(decisions, ordered, strict=True)):
        equivalent(
            (decision["task"], decision["code"], decision["checkpoint"], n),
            (e["task"], e["code"], e["round"], e["sequence"]),
        )
    for cap in CAPS:
        first_charge(run, cap)
