"""Compute the fixed comparisons, charging each prefix at its own operating point."""

from __future__ import annotations

import math
import statistics as st

from atlas.analysis import application, bounds, group_summary
from atlas.archive import store_panel
from atlas.checks import equivalent
from atlas.core import geomean, read, save
from atlas.experiment import flatten
from atlas.metrics import dominates, joint, paired_bootstrap
from followup.experiment import AGENTS, comparisons
from scripts.report import table

from .chooser import CAPS
from .continuation import evaluate
from .development import FOLDER
from .evaluate import MODE
from .journal import reconcile
from .rebuild import validate
from .runs import MODES, PAIRS, PROFILES, reconstruct, scenario, stats

CAP = 16


def summarize(points, controls):
    """Joint results relative to single control points, never coordinatewise maxima."""
    if set(controls) != set(AGENTS) or len(points) != len(MODES) * len(CAPS):
        raise ValueError("missing comparison")
    keys = {(p["policy"], p["checkpoint"]) for p in points}
    if keys != {(m, c) for m in MODES for c in CAPS}:
        raise ValueError("misidentified point")
    ref = {p["policy"]: p for p in points if p["checkpoint"] == CAP}
    for k, v in controls.items():
        equivalent(ref[k], v)
    a = ref[MODE]
    results = {k: comparisons(a, v) for k, v in ref.items() if k != MODE}
    marginal = all(results[k]["marginal"]["pass"] for k in AGENTS)
    cold = all(results[k]["cold"]["pass"] for k in AGENTS)
    return dict(marginal=marginal, cold=cold, comparisons=results)


def episode(sc, runs, continuation):
    if set(runs) != set(MODES):
        raise ValueError("incomplete policy set")
    points = [stats(runs[m], cap) for m in MODES for cap in CAPS]
    for row in points:
        row["pareto"] = not any(dominates(q, row) for q in points)
    final = {r["policy"]: r for r in points if r["checkpoint"] == CAP}
    controls = {m: final[m] for m in AGENTS}
    decision = summarize(points, controls)
    a = flatten(runs[MODE], CAP)
    pairs = {k: bounds(a, flatten(runs[k], CAP)) for k in AGENTS}
    return dict(
        device=sc.name,
        seed=sc.seed,
        points=points,
        policy=final[MODE],
        agents=controls,
        paired=pairs,
        groups=group_summary(a),
        diagnostics=continuation["summary"],
        application=application(runs[MODE], sc, CAP),
        **decision,
    )


def summarize_pairs(rows):
    modes = sorted({p["policy"] for p in rows[0]["points"]})
    out = {}
    for m in modes:
        group = [
            next(p for p in r["points"] if p["policy"] == m and p["checkpoint"] == CAP)
            for r in rows
        ]
        out[m] = dict(
            policy=m,
            speed=geomean(b["speed"] for b in group),
            accepted=st.fmean(b["accepted"] for b in group),
            coverage=st.fmean(b["coverage"] for b in group),
            gpu_seconds=st.fmean(b["gpu_seconds"] for b in group),
            tokens=st.fmean(b["tokens"] for b in group),
        )
    pairs = {}
    for name in AGENTS:
        comparisons_ = [e["comparisons"][name] for e in rows]
        logs = [math.log(t["speed_ratio"]) for t in comparisons_]
        coverage = [t["coverage_gap"] for t in comparisons_]
        count = {
            k: sum(t["marginal"][k] for t in comparisons_) for k in comparisons_[0]["marginal"]
        }
        pairs[name] = dict(
            speed_ratio=math.exp(st.fmean(logs)),
            coverage_gap=st.fmean(coverage),
            speed_ci=[math.exp(x) for x in paired_bootstrap(logs)],
            coverage_ci=paired_bootstrap(coverage),
            counts=count,
            cold_passes=sum(t["cold"]["pass"] for t in comparisons_),
            joint_at_mean=joint(out[MODE], out[name]),
        )
    return dict(
        draws=len(rows),
        all_agents=sum(r["marginal"] for r in rows),
        cold_all=sum(r["cold"] for r in rows),
        at_mean=all(t["joint_at_mean"]["pass"] for t in pairs.values()),
        pairs=pairs,
        aggregate=list(out.values()),
    )


def aggregate(rows):
    if [(r["device"], r["seed"]) for r in rows] != list(PAIRS):
        raise ValueError("missing, duplicated or reordered draw")
    result = {d: summarize_pairs([r for r in rows if r["device"] == d]) for d in PROFILES}
    result["all"] = summarize_pairs(rows)
    return result


def meter(receipts, episodes):
    totals = [row for e in episodes for row in e["points"] if row["checkpoint"] == CAP]
    unique = [read(p) for p in sorted(receipts.glob("*.json"))]
    if not unique or any(r["status"] != "ok" for r in unique):
        raise ValueError("incomplete measurements")
    return dict(
        logical_calls=sum(p["model_calls"] for p in totals),
        logical_tokens=sum(p["tokens"] for p in totals),
        actual_calls=len(unique),
        distinct_usage={
            k: sum(r["usage"][k] for r in unique)
            for k in ("input", "output_including_eos", "reasoning", "total")
        },
        model_wall_s=math.fsum(r["elapsed_s"] for r in unique),
        logical_inference_s=math.fsum(p["inference_wall_s"] for p in totals),
        all_target_worker_s=math.fsum(p["gpu_seconds"] for p in totals),
        all_trials=sum(p["attempts"] for p in totals),
        failed_trials=sum(p["failed"] for p in totals),
        audit_worker_s=math.fsum(e["diagnostics"]["audit_worker_s"] for e in episodes),
        selection_worker_s=read(FOLDER / "selected.json")["worker_s"],
        archive_s=episodes[0]["policy"]["source_seconds"],
    )


def report(args):
    from .seal import check

    rep = check()
    supporting = []
    episodes = []
    decisions = []
    expected = []
    for runs in reconstruct(args):
        trial = runs[MODE]
        expected.extend(
            (r["device"], r["seed"], mode, e["key"])
            for mode, r in runs.items()
            for f in r["families"]
            for e in f["requests"]
        )
        sc = scenario(trial["device"], trial["seed"])
        ext = evaluate(trial, sc)
        store_panel(args.out / "continuation" / f"{sc.name}-{sc.seed}.json.gz", ext)
        row = episode(sc, runs, ext)
        episodes.append(row)
        decisions.extend(dict(device=sc.name, seed=sc.seed, **r) for r in flatten(trial, CAP))
        for item in [*runs.values(), ext]:
            supporting.append(dict(families=[dict(reports=f["reports"]) for f in item["families"]]))
    proof = validate(
        supporting, rep["root"], args.traces / "rebuilds", args.work / "rebuilds", args.llc
    )
    overview = aggregate(episodes)
    bill = meter(args.traces / "receipts", episodes)
    record = reconcile(
        read(args.traces / "inference.json"), rep["root"], args.traces / "receipts", expected
    )
    if (
        bill["logical_calls"] != len(expected)
        or bill["distinct_usage"]["total"] != record["measured_tokens"]
        or bill["actual_calls"] != record["completed_distinct"]
    ):
        raise ValueError("inference journals do not reconcile")
    bill["journal"] = record
    bill["measured_plus_reserve"] = record["measured_tokens"] + record["token_reserve"]
    complete = not (record["missing_runtime"] or record["failed_or_interrupted"])
    result = dict(
        scope="final specification-driven simulation",
        lock=rep["root"],
        replayed=True,
        rebuilds=proof,
        comparison_agents=list(AGENTS),
        episodes=episodes,
        summary=overview,
        metering_complete=complete,
        uniform=complete and overview["all"]["all_agents"] == len(PAIRS),
        cold_uniform=complete and overview["all"]["cold_all"] == len(PAIRS),
        billing=bill,
    )
    save(args.out / "study.json", result)
    table(
        args.out / "points.csv",
        [dict(device=r["device"], seed=r["seed"], **p) for r in episodes for p in r["points"]],
    )
    table(args.out / "decisions.csv", decisions)
    table(
        args.out / "comparisons.csv",
        [
            dict(
                device=r["device"],
                seed=r["seed"],
                agent=name,
                checkpoint=CAP,
                speed_ratio=c["speed_ratio"],
                coverage_gap=c["coverage_gap"],
                worker_ratio=c["gpu_ratio"],
                token_ratio=c["token_ratio"],
                cold=c["cold"]["pass"],
                **c["marginal"],
            )
            for r in episodes
            for name, c in r["comparisons"].items()
        ],
    )
    print(
        "Uniform",
        result["uniform"],
        "all agents per draw",
        overview["all"]["all_agents"],
        flush=True,
    )
