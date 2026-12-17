"""Summarize common-cost comparisons, action frontiers and graph recovery by draw."""

from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.checks import equivalent
from atlas.core import geomean, save
from atlas.metrics import dominates, joint, payback
from scripts.explorer import pack
from scripts.report import table

HORIZONS = (0, 1, 10, 13, 100)
AGENTS = {"evolution", "minimal", "portfolio", "oe_database"}


def charge(option, n):
    price = option["worker"] + (option["setup"] / n if n else 0.0)
    return dict(
        policy=option["policy"],
        cap=option["cap"],
        speed=option["speed"],
        coverage=option["accepted"] / 24,
        gpu_seconds=price,
        tokens=option["tokens"],
    )


def label(study):
    mode = study["primary"]
    profile = study["label"].split(" · ")[0]
    stage = {"atlas-8": "original", "allocation-8": "pooled", "budgeted-16": "budgeted"}[mode]
    return dict(study=stage, profile=profile, seed=study["seed"])


def graph(study, selected):
    app = study["app"]
    steps = app["steps"]
    if len(steps) != 4 or steps[0]["selected"] != "incumbent":
        raise ValueError("unexpected application")
    winners = {r[1]: r[2] for r in selected["rows"]}
    for step in steps[1:]:
        equivalent(step["selected"], winners[step["task"]])
    before = math.fsum(r["before_us"] for r in steps)
    after = math.fsum(r["after_us"] for r in steps)
    equivalent((app["before_us"], app["after_us"]), (before, after))
    # Keep the published summation order for the integral invocation boundary.
    before, after = app["before_us"], app["after_us"]
    record = dict(
        **label(study),
        policy=selected["policy"],
        cap=selected["cap"],
        before_us=before,
        after_us=after,
        saving_us=before - after,
        ratio=before / after,
        first_available_s=selected["ready"],
        first_cold_s=selected["ready"] + selected["setup"],
        fusion_threshold=max(0.0, 1 - after / before),
        tokens=selected["tokens"],
    )
    for n in HORIZONS:
        prefix = charge(selected, n)
        value = payback(prefix["gpu_seconds"], before, after)
        if n in (0, 1):
            equivalent(value, app["target" if n == 0 else "cold"])
        record["calls_" + ("available" if n == 0 else str(n))] = value["calls"]
    return record


def evaluate(study):
    base = label(study)
    options = study["points"]
    by_id = {x["id"]: x for x in options}
    if len(by_id) != len(options):
        raise ValueError("repeated point")
    primary = by_id[study["primary"]]
    agents = [x for x in options if x["policy"] in AGENTS and x["cap"] == 16]
    if "evolution" not in {a["policy"] for a in agents} or not agents:
        raise ValueError("missing search agent")
    fastest = max(agents, key=lambda b: (b["speed"], b["accepted"], -b["worker"]))
    equivalent(fastest["id"], study["fastest"])
    points, comparisons = [], []
    for n in HORIZONS:
        horizon = "available" if n == 0 else str(n)
        bills = {k: charge(x, n) for k, x in by_id.items()}
        a = bills[study["primary"]]
        for item in options:
            p = bills[item["id"]]
            efficient = not any(dominates(q, p) for q in bills.values())
            points.append(
                dict(
                    **base,
                    archive=horizon,
                    **p,
                    admissions=item["accepted"],
                    first_result_s=item["ready"] + (item["setup"] / n if n else 0.0),
                    failures=item["failed"],
                    attempts=item["attempts"],
                    frontier=efficient,
                    chosen=item is primary,
                    within_both=p["gpu_seconds"] <= a["gpu_seconds"] and p["tokens"] <= a["tokens"],
                )
            )
            if item is primary:
                continue
            pair = joint(a, p)
            comparisons.append(
                dict(
                    **base,
                    archive=horizon,
                    selected=primary["policy"],
                    selected_cap=primary["cap"],
                    reference=item["policy"],
                    reference_cap=item["cap"],
                    metered_agent=item in agents,
                    fastest_agent=item is fastest,
                    relative_speed=a["speed"] / p["speed"],
                    admission_difference=primary["accepted"] - item["accepted"],
                    worker_ratio=a["gpu_seconds"] / p["gpu_seconds"],
                    token_ratio=a["tokens"] / p["tokens"] if p["tokens"] else None,
                    seconds_over_half=a["gpu_seconds"] - p["gpu_seconds"] / 2,
                    tokens_over_half=a["tokens"] - p["tokens"] / 2,
                    **pair,
                )
            )
    return points, comparisons, graph(study, primary)


def summarize(points, comparisons, graphs):
    summary = []
    for group in dict.fromkeys(r["profile"] for r in graphs):
        records = [g for g in graphs if g["profile"] == group]
        warm = [
            x
            for x in comparisons
            if x["profile"] == group and x["archive"] == "available" and x["fastest_agent"]
        ]
        if len(warm) != len(records):
            raise ValueError("incomplete draw")
        calls = [r["calls_available"] for r in records if r["calls_available"] is not None]
        own = [
            p
            for p in points
            if p["profile"] == group and p["archive"] == "available" and p["chosen"]
        ]
        summary.append(
            dict(
                profile=group,
                draws=len(records),
                mean_task_speed=geomean(r["speed"] for r in own),
                accepted=sum(r["admissions"] for r in own),
                tasks=24 * len(records),
                efficient=sum(r["frontier"] for r in own),
                fastest_agent_passes=sum(r["pass"] for r in warm),
                graph_speed=geomean(r["ratio"] for r in records),
                finite_paybacks=len(calls),
                no_finite=len(records) - len(calls),
                median_if_finite=st.median(calls) if calls else None,
                wins_after_three_percent_fusion=sum(
                    0.97 * r["before_us"] > r["after_us"] for r in records
                ),
            )
        )
    return summary


def write_report(out, core):
    data = pack(core=core)
    out.mkdir(parents=True, exist_ok=True)
    points, comparisons, graphs = [], [], []
    for study in data["studies"]:
        p, c, g = evaluate(study)
        points.extend(p)
        comparisons.extend(c)
        graphs.append(g)
    summary = summarize(points, comparisons, graphs)
    if not core:
        expected = {("original", 12), ("pooled", 3), ("budgeted", 8)}
        if {
            (label(s)["study"], sum(z["primary"] == s["primary"] for z in data["studies"]))
            for s in data["studies"]
        } != expected:
            raise ValueError("incomplete cohort")
        if len(points) != 1026 * len(HORIZONS):
            raise ValueError("missing operating point")
    for key, rows in (("points", points), ("comparisons", comparisons), ("applications", graphs)):
        table(out / (key + ".csv"), rows)
    save(
        out / "summary.json",
        dict(
            profiles=summary,
            archive_suites=["available", 1, 10, 13, 100],
            distinct_points=len(points) // len(HORIZONS),
            four_axis_comparisons=len(comparisons),
            worker_unit="modeled seconds",
            income_unit="modeled microseconds per call",
            tokens_priced_in_application=False,
            hardware_action="keep",
        ),
    )
    print(
        len(graphs),
        "draw," if len(graphs) == 1 else "draws,",
        len(points),
        "priced operating points",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--core", action="store_true")
    args = p.parse_args()
    write_report(args.out, args.core)
