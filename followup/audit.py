"""Post-search diagnostics kept out of the pooled acquisition function."""

from __future__ import annotations

import math
from pathlib import Path

from atlas.archive import load_panel
from atlas.checks import equivalent, validate_accounting
from atlas.core import geomean
from atlas.experiment import SOURCE, flatten, point, source_cost
from atlas.metrics import suite
from atlas.policy import Label, Prior, arms
from atlas.search import CAPS, calibrate, gp_pick
from atlas.simulator import DESIGN, load_tasks, source_labels


def preparation(folder: Path):
    """Grid selection uses cap 8, but its actual cost includes every cap."""
    rows = []
    base = source_cost(load_panel(SOURCE))
    for name in sorted(folder.glob("*.json.gz")):
        trace = load_panel(name)["run"]
        validate_accounting(trace)
        equivalent(base, trace["source_s"])
        pt = point(trace, CAPS[-1])
        rows.append(
            dict(
                file=name.name,
                worker_s=pt["gpu_seconds"],
                failures=pt["failed"],
                tokens=pt["tokens"],
                attempts=pt["attempts"],
            )
        )
    if len(rows) != 18:
        raise ValueError("missing development trajectory")
    charge = math.fsum(row["worker_s"] for row in rows)
    return dict(
        development_s=charge,
        source_s=base,
        including_source_once_s=charge + base,
        executions=rows,
        model_tokens=sum(r["tokens"] for r in rows),
    )


def preceding_feedback(run, cap):
    """Earlier rounds on sibling shapes are needed for the refreshed family prompt."""
    if run["policy"] not in ("evolution", "portfolio", "oe_database") or cap == CAPS[0]:
        return 0.0
    earlier = CAPS[CAPS.index(cap) - 1]
    first = run["families"][0]
    values = {r["task"]: r["gpu_seconds"] for r in first["reports"] if r["checkpoint"] == earlier}
    if len(values) != len(first["tasks"]):
        raise ValueError("incomplete earlier family round")
    return math.fsum(values[t["task"]] for t in first["tasks"][1:])


def continuation(run, sc):
    """Extend the exact discovery prefix to eight unique trials per task.

    A within-task GP-UCB continuation sees only already-paid calibration
    and local trials. None of the past gate or score data are passed to it.
    """
    cap = 8
    tasks = {t.id: t for t in load_tasks("test")}
    labels = source_labels(load_panel(SOURCE))
    prior = Prior(labels, sc.device)
    probes, charges = calibrate(sc, prior, "atlas")
    equivalent(charges, run["probes"])
    records, issued, prices, reports = [], [], [], []
    for f in run["families"]:
        for t in f["tasks"]:
            task = tasks[t["task"]]
            choices = {a.code: a for a in arms(task)}
            prefix = [e for e in t["history"] if e["round"] <= cap]
            if not prefix:
                raise ValueError("missing first purchase")
            first = prefix[0]
            if first["action"] == "reuse":
                y = sc.prediction_target(task, choices[first["code"]])
                issued.append(
                    dict(
                        task=task.id,
                        code=first["code"],
                        invalid=y is None,
                        ratio=math.exp(y) if y is not None else None,
                        harmful=y is not None and y < -math.log(DESIGN["minimum_ratio"]),
                    )
                )
            seen = [
                Label(choices[e["code"]], math.log(e["gain"])) for e in prefix if not e["failed"]
            ]
            remaining = [
                a for code, a in choices.items() if code not in {e["code"] for e in prefix}
            ]
            extra = []
            while len(prefix) + len(extra) < cap:
                option = gp_pick(remaining, prior, probes + seen)
                remaining.remove(option)
                obs, event = sc.observe(task, option)
                extra.append(event)
                prices.append(event["gpu_seconds"])
                if obs is not None:
                    seen.append(obs)
            best = max(seen, key=lambda x: x.log_gain, default=None)
            result = None
            if best and best.log_gain > 0:
                result = sc.finalist(task, best.arm, cap)
                prices.append(result["gpu_seconds"])
            ok = bool(result and result["accepted"])
            reports.append(
                dict(
                    task=task.id,
                    op=task.op,
                    checkpoint=cap,
                    offered=result["code"] if result else None,
                    winner=result["code"] if ok else "incumbent",
                    accepted=ok,
                    speed=result["speed"] if ok else 1.0,
                )
            )
            records.append(dict(task=task.id, extra=extra, confirmation=result))
    original = flatten(run, cap)
    by_id = {r["task"]: r for r in original}
    if set(by_id) != set(tasks):
        raise ValueError("different trial set")
    extended = suite(reports, len(tasks))
    baseline = suite(original, len(tasks))
    missed = [r["task"] for r in reports if r["accepted"] and not by_id[r["task"]]["accepted"]]
    lost = [r["task"] for r in reports if not r["accepted"] and by_id[r["task"]]["accepted"]]
    factors = [1 / r["ratio"] for r in issued if r["harmful"]]
    summary = dict(
        prefix_trials=sum(r["attempts"] for r in original),
        extra_trials=sum(len(r["extra"]) for r in records),
        extra_failures=sum(e["failed"] for r in records for e in r["extra"]),
        audit_worker_s=math.fsum(prices),
        tokens=0,
        missed=missed,
        lost=lost,
        continued=extended,
        original=baseline,
        continued_speed_ratio=extended["speed"] / baseline["speed"],
        reuses=len(issued),
        invalid_reuses=sum(i["invalid"] for i in issued),
        harmful_reuses=len(factors),
        geometric_harm=geomean(factors) if factors else None,
    )
    return dict(
        summary=summary,
        initial_reuses=issued,
        extra_bills=records,
        families=[dict(reports=reports)],
    )
