"""Outcome-blind definitions of comparisons and diagnostics for both studies."""

from __future__ import annotations

import math
import statistics as st
from collections import defaultdict

from .archive import (
    complete,
    gain,
    load_panel,
    prefix_ok,
)
from .core import OPS, ROOT, Task, geomean
from .experiment import SOURCE, flatten, operating_points, point
from .metrics import joint, paired_bootstrap, payback
from .policy import Prior, arms
from .replay import losses, prediction_rows, price, replay_summary
from .search import calibrate
from .simulator import DESIGN, Scenario, load_tasks, source_labels

TASKS = {t.id: t for t in load_tasks("test")}
GATE = DESIGN["minimum_ratio"]


def summarize_predictions(results):
    stats_ = {key: losses(item["predictions"]) for key, item in results.items()}
    out = {"tasks": stats_}
    missing = [key for key, v in stats_.items() if not v["eligible"]]
    if missing:
        out["missing"] = missing
        for mode in ("source", "specs", "probes"):
            out[mode] = dict(
                mae=None, rmse=None, sign=None, conditional_log_regret=None, top_invalid=None
            )
        for mode in ("source", "specs"):
            out["probes_minus_" + mode] = dict(delta=None, ci=None, n=0, improved_families=None)
        return out
    for mode in ("source", "specs", "probes"):
        out[mode] = {
            k: st.fmean(s[mode][k] for s in stats_.values())
            for k in ("mae", "rmse", "sign", "conditional_log_regret", "top_invalid")
        }
    for mode in ("source", "specs"):
        diff = defaultdict(list)
        for key, stats in stats_.items():
            family = TASKS[key].op if key in TASKS else key
            diff[family].append(stats["probes"]["mae"] - stats[mode]["mae"])
        means = [st.fmean(values) for values in diff.values()]
        out["probes_minus_" + mode] = dict(
            delta=st.fmean(means),
            ci=paired_bootstrap(means),
            improved_families=sum(x < 0 for x in means),
            n=len(means),
        )
    return out


def forecast_scenario(scenario, source):
    labels = source_labels(source)
    src = Prior(labels, scenario.device, "source")
    spec = Prior(labels, scenario.device, "specs")
    probes, charges = calibrate(scenario, spec, "atlas")
    out = {}
    for t in TASKS.values():
        pred = prediction_rows(
            arms(t), src, spec, probes, lambda a: scenario.prediction_target(t, a)
        )
        out[t.id] = dict(predictions=pred)
    return dict(rows=out, probes=charges, summary=summarize_predictions(out))


def group_summary(rows):
    buckets = defaultdict(list)
    for r in rows:
        for name in ("all", r["split"], r["category"], r["op"], r["split"] + "_" + r["category"]):
            buckets[name].append(r)
    return {
        name: dict(
            speed=geomean(x["speed"] if x["accepted"] else 1.0 for x in g),
            coverage=st.fmean(x["accepted"] for x in g),
            n=len(g),
            accepted=sum(x["accepted"] for x in g),
            attempts=sum(x["attempts"] for x in g),
            failures=sum(x["failures"] for x in g),
        )
        for name, g in buckets.items()
    }


def bounds(ours, theirs):
    # Family resampling preserves within-family shape correlation and paired policies.
    x, y = defaultdict(list), defaultdict(list)
    for a, b in zip(ours, theirs, strict=True):
        if (a["task"], a["op"]) != (b["task"], b["op"]):
            raise ValueError("unpaired tasks")
        x[a["op"]].append(math.log(a["speed"] / b["speed"]))
        y[a["op"]].append(a["accepted"] - b["accepted"])
    if sorted(x) != sorted(OPS):
        raise ValueError("missing family")
    logs = [st.fmean(v) for v in x.values()]
    diffs = [st.fmean(v) for v in y.values()]
    return dict(
        speed_ratio=math.exp(st.fmean(logs)),
        speed_ci=list(map(math.exp, paired_bootstrap(logs))),
        coverage_diff=st.fmean(diffs),
        coverage_ci=paired_bootstrap(diffs),
    )


def scenario_harm(scenario, forced):
    out = []
    for family in forced["families"]:
        for t in family["tasks"]:
            trial = t["history"][0]
            task = TASKS[t["task"]]
            arm = next(a for a in arms(task) if a.code == trial["code"])
            value = scenario.prediction_target(task, arm)
            out.append(
                dict(
                    task=task.id,
                    split=task.split,
                    code=arm.code,
                    failed=value is None,
                    ratio=math.exp(value) if value is not None else None,
                )
            )
    return harm(out)


def harm(rows):
    eligible = [r for r in rows if not r["failed"]]
    bad = [r for r in eligible if r["ratio"] < 1 / GATE]
    return dict(
        proposed=len(rows),
        invalid=len(rows) - len(eligible),
        harmful=len(bad),
        harmful_issued_fraction=len(bad) / len(rows),
        harmful_valid_fraction=len(bad) / len(eligible) if eligible else None,
        median_harm_factor=st.median(1 / r["ratio"] for r in bad) if bad else None,
        worst_factor=max((1 / r["ratio"] for r in bad), default=None),
        rows=rows,
    )


def stopping(abbreviated, extended, cap):
    a, b = flatten(abbreviated, cap), flatten(extended, cap)
    both = zip(a, b, strict=True)
    records = []
    for r, t in both:
        if r["task"] != t["task"]:
            raise ValueError("mispaired stop")
        records.append(
            dict(
                task=r["task"],
                stopped=r["stopped"],
                paid=r["attempts"],
                extended=t["attempts"],
                missed=not r["accepted"] and t["accepted"],
                lost_speed=t["speed"] / r["speed"],
                seconds_saved=t["gpu_seconds"] - r["gpu_seconds"],
            )
        )
    return dict(
        stopped=sum(bool(x["stopped"]) for x in records),
        prevented_trials=sum(x["extended"] - x["paid"] for x in records),
        seconds_saved=sum(x["seconds_saved"] for x in records),
        missed=sum(x["missed"] for x in records),
        extended_over_short=geomean(r["lost_speed"] for r in records),
        rows=records,
    )


def application(run, scenario, cap):
    """Modeled serial, unfused-between-operators block. See protocol for shape."""
    m, n = 512, 1024
    linear = Task("gemm", m, n, 128)
    stages = [Task(op, m, n) for op in ("axpby", "bias_relu", "silu_gate")]
    by_id = {r["task"]: r for r in flatten(run, cap)}

    def reference(t):
        return min(scenario.time(t, a) for a in ("vendor", "compiled"))

    steps = [
        dict(
            task=linear.id,
            before_us=reference(linear),
            after_us=reference(linear),
            selected="incumbent",
        )
    ]
    for t in stages:
        row = by_id[t.id]
        before = reference(t)
        after = scenario.time(t, row["winner"]) if row["accepted"] else before
        steps.append(dict(task=t.id, before_us=before, after_us=after, selected=row["winner"]))
    old = sum(x["before_us"] for x in steps)
    new = sum(x["after_us"] for x in steps)
    pt = point(run, cap)
    result = dict(steps=steps, before_us=old, after_us=new, projected_speed=old / new)
    for name, value in (
        ("target", pt["gpu_seconds"]),
        ("cold", pt["gpu_seconds"] + pt["source_seconds"]),
    ):
        result[name] = payback(value, old, new)
    result["minimum_cross_op_fusion_saving_to_erase_gain"] = max(0.0, 1 - new / old)
    return result


def rescore(ours, control, device, cal):
    """Stress fixed proposals against changes in the device and baseline strength.

    No policy is allowed to re-optimize or receive a new prompt in this diagnostic.
    """
    out = []
    for seed in DESIGN["scenario_seeds"]:
        for factor in DESIGN["simulation"]["incumbent_factors"]:
            scenario = Scenario(device, seed, cal, factor)
            scores = {}
            for name, rows in (("atlas", ours), ("reference", control)):
                gains = []
                selected = 0
                for r in rows:
                    task = TASKS[r["task"]]
                    key = r["offered"]
                    if key and not scenario.invalid(task, key):
                        a = next(x for x in arms(task) if x.code == key)
                        result = scenario.finalist(task, a, r["checkpoint"])
                        if result["accepted"]:
                            selected += 1
                            gains.append(result["speed"])
                            continue
                    gains.append(1.0)
                scores[name] = dict(speed=geomean(gains), coverage=selected / len(rows))
            out.append(dict(seed=seed, incumbent_time_factor=factor, **scores))
    return out


def analyze_scenario(runs, reference, *, stress=True):
    idx = {run["policy"]: run for run in runs}
    if sorted(idx) != sorted(DESIGN["comparators"]) or len(idx) != len(runs):
        raise ValueError("incomplete controls")
    xplan = DESIGN["primary"]
    ours = idx[xplan["policy"]]
    control = idx[reference["policy"]]
    cap = xplan["checkpoint"]
    cap_ref = reference["checkpoint"]
    src = load_panel(SOURCE)
    sc = Scenario(ours["device"], ours["seed"], src["calibration"])
    a, b = point(ours, cap), point(control, cap_ref)
    if not b["tokens"] or not b["gpu_seconds"]:
        raise ValueError("reference must have two positive budgets")
    ar, br = flatten(ours, cap), flatten(control, cap_ref)
    confidence = bounds(ar, br)
    condition = joint(a, b)
    headroom = b["gpu_seconds"] * 0.5 - a["gpu_seconds"]
    crossing = math.ceil(a["source_seconds"] / headroom) if headroom > 0 else None
    ledger = dict(
        marginal=condition,
        cold=joint(dict(a, gpu_seconds=a["gpu_seconds"] + a["source_seconds"]), b),
        gpu_ratio=a["gpu_seconds"] / b["gpu_seconds"],
        token_ratio=a["tokens"] / b["tokens"],
        cold_gpu_ratio=(a["gpu_seconds"] + a["source_seconds"]) / b["gpu_seconds"],
        min_reuses_for_half_gpu=crossing,
        confidence_pass=condition["pass"]
        and confidence["speed_ci"][0] >= 1
        and confidence["coverage_ci"][0] >= 0,
    )
    forecast = forecast_scenario(sc, src)
    pts = operating_points(runs)
    return dict(
        kind="simulation",
        target=ours["device"],
        primary=a,
        reference=b,
        criteria=ledger,
        paired=confidence,
        all_points=pts,
        frontier=[p for p in pts if p["pareto"]],
        cohort={"atlas": group_summary(ar), "reference": group_summary(br)},
        primary_rows=ar,
        reference_rows=br,
        improvements={mode: bounds(ar, flatten(run, cap)) for mode, run in idx.items()},
        harm=scenario_harm(sc, idx["forced"]),
        stopping=stopping(ours, idx["atlas_full"], cap),
        application=application(ours, sc, cap),
        forecast=forecast["summary"],
        stress=rescore(ar, br, sc.name, src["calibration"]) if stress else [],
    ), forecast


def analyze_archive(result):
    episodes = result["episodes"]
    rows = []
    structure = {}
    device = result["device"]
    stop = []
    for fam, ep in episodes.items():
        panel = load_panel(ROOT / f"traces/panels/{fam}_{device}.json.gz")
        forced = next(r for r in ep["runs"] if r["mode"] == "forced")["trials"][0]
        ratio = gain(panel, forced["i"], "score")
        rows.append(dict(task=fam, ratio=ratio, code=forced["i"], failed=ratio is None))
        structure[fam] = dict(
            rows=len(panel["rows"]),
            valid=sum(complete(r) for r in panel["rows"]),
            prefix_only=sum(prefix_ok(r) and not complete(r) for r in panel["rows"]),
            conflicting_mean=sum(complete(r) and not r["mean_agrees"] for r in panel["rows"]),
            imputed_costs=sum(price(r)["imputed"] for r in panel["rows"]),
            reference_ms=ep["incumbent_score_ms"],
        )

        def select(mode):
            return {
                run["seed"]: row
                for run in ep["runs"]
                if run["mode"] == mode
                for row in run["results"]
                if row["cap"] == 16
            }

        short, full = select("atlas"), select("atlas_full")
        if set(short) != set(full):
            raise ValueError("mispaired archive stopping runs")
        stop.append(
            dict(
                task=fam,
                skipped=st.fmean(
                    full[i]["charged_lookups"] - s["charged_lookups"] for i, s in short.items()
                ),
                missed=st.fmean(s["kept"] and not full[i]["kept"] for i, s in short.items()),
                full_over_atlas=geomean(full[i]["speed"] / s["speed"] for i, s in short.items()),
            )
        )
    return dict(
        kind=result["kind"],
        target=device,
        structure=structure,
        incumbent_setup_s=sum(e["incumbent_setup_trace_s"] for e in episodes.values()),
        points=replay_summary(result),
        forecast=summarize_predictions(episodes),
        harm=harm(rows),
        stopping=stop,
    )
