"""Generate or independently reproduce the fixed-policy comparison without a live device."""

from __future__ import annotations

import argparse
import math
import statistics as st
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from atlas.checks import equivalent
from atlas.core import ROOT, geomean, read, save
from atlas.metrics import payback
from challenge.runs import register
from followup.experiment import registered
from scripts import audit_cost, recount, recovery
from scripts.report import table
from stability.inputs import pack

from . import collect, comparison, evidence, invocations, losses, rebuild
from . import frame as f


def totals(rows):
    return dict(
        trajectories=len(rows),
        logical_calls=sum(r["model_calls"] for r in rows),
        logical_tokens=sum(r["tokens"] for r in rows),
        inference_s_at_recorded_prices=math.fsum(r["inference_wall_s"] for r in rows),
        modeled_worker_s=math.fsum(r["gpu_seconds"] for r in rows),
        attempts=sum(r["attempts"] for r in rows),
        failures=sum(r["failed"] for r in rows),
    )


def meter(journal, points, stops):
    # Account for the last cumulative checkpoint once, including the two earlier gates.
    final = [p for p in points.values() if p["checkpoint"] == 16]
    previous = totals([p for p in final if not p["additional"]])
    new = totals([p for p in final if p["additional"]])
    parent = read(ROOT / "results/billing/summary.json")
    old = [x for k, x in parent["logical_final_bills"].items() if k != "development"]
    for key, field in (
        ("calls", "logical_calls"),
        ("tokens", "logical_tokens"),
        ("workers_s", "modeled_worker_s"),
        ("failures", "failures"),
        ("policies", "trajectories"),
    ):
        recount.close(math.fsum(x[key] for x in old), previous[field], "incomplete parent ledger")
    if new["trajectories"] != 49 or new["logical_calls"] != 198:
        raise ValueError("incomplete added search")
    distinct = Counter()
    earlier = set()
    prior = ROOT / "traces/supplement/receipts"
    for path in sorted(collect.RECEIPTS.glob("*.json")):
        r = read(path)
        if path.stem != r["key"]:
            raise ValueError("misnamed receipt")
        distinct.update(audit_cost.recount(r))
        if (prior / path.name).is_file():
            before = read(prior / path.name)
            for k in ("query", "answer", "usage"):
                equivalent(r[k], before[k])
            earlier.add(r["key"])
    if distinct["total"] != journal["measured_tokens"]:
        raise ValueError("journal omitted usage")
    earlier_charges = read(ROOT / "results/replication-costs.json")[
        "combined_successful_executions"
    ]
    reserve = recovery.bounds()
    equivalent(reserve, parent["interruptions"])
    if earlier_charges["interruption_reserve"] != reserve["reserve_tokens"]:
        raise ValueError("historical reserve changed")
    combined = {
        k: earlier_charges[k] + distinct[k]
        for k in ("input", "output_including_eos", "reasoning", "total")
    }
    combined["successful_executions"] = earlier_charges["calls"] + journal["completed_distinct"]
    combined["reserve"] = earlier_charges["interruption_reserve"] + journal["token_reserve"]
    combined["including_reserve"] = combined["total"] + combined["reserve"]
    old_audit = math.fsum(x["audit_worker_s"] for x in stops if x["profile"] in f.PROFILES[2:])
    recount.close(old_audit, parent["terminal_continuation_worker_s"], "historical stopping audit")
    extra = math.fsum(x["audit_worker_s"] for x in stops if x["profile"] in f.PROFILES[:2])
    old_registration = read(ROOT / "results/replication-costs.json")["registered"]
    plan = read(ROOT / "traces/challenge/development/selected.json")
    recount.close(plan["worker_s"], parent["terminal_selection"], "different development price")
    return dict(
        accounting="logical model usage per trajectory, realized CPU requests separately",
        historical_targets=previous,
        added_targets=new,
        all_targets=totals(final),
        archive_s=recount.source_price(),
        selection_s=plan["worker_s"],
        continuation_s=old_audit + extra,
        added_continuation_s=extra,
        new_execution=dict(usage=dict(distinct), overlap_with_primary=len(earlier), **journal),
        project_recorded_optimizer_calls_including_pilots_and_separate_repeat=combined,
        project_search_logical_calls=old_registration["logical_calls"] + new["logical_calls"],
        project_search_logical_tokens=old_registration["logical_tokens_including_replays"]
        + new["logical_tokens"],
        complete_meter=collect.metered(journal) and not reserve["affected"],
        allocation_gpu_hours=None,
        scope="simulation. CPU time is not worker time. Excludes manuscript and engineering.",
    )


def strata(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[r["policy"], r["split"], r["category"], r["op"]].append(r)
    result = []
    for (name, split, category, op), g in sorted(cells.items()):
        if len(g) != 92 or len({(r["profile"], r["seed"], r["task"]) for r in g}) != 92:
            raise ValueError("unpaired operator shapes")
        result.append(
            dict(
                policy=name,
                split=split,
                category=category,
                op=op,
                tasks=len(g),
                speed=geomean(r["speed"] for r in g),
                coverage=st.fmean(r["accepted"] for r in g),
                accepted=sum(r["accepted"] for r in g),
                attempts=sum(r["attempts"] for r in g),
                failed=sum(r["failures"] for r in g),
                fallbacks=sum(not r["accepted"] for r in g),
            )
        )
    if len(result) != 6 * 17:
        raise ValueError("missing workload class or policy")
    return result


def stop_stats(rows):
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "first_reuses",
            "harmful",
            "invalid",
            "extra_attempts",
            "extra_failures",
            "newly_accepted",
            "lost",
            "primary_admissions",
            "continued_admissions",
        )
    }
    return dict(
        **counts,
        worker_s=math.fsum(r["audit_worker_s"] for r in rows),
        speed_ratio=geomean(r["relative_speed"] for r in rows),
        faster=sum(r["relative_speed"] > 1 for r in rows),
        slower=sum(r["relative_speed"] < 1 for r in rows),
    )


def applications(rows, points):
    data = []
    for row in rows:
        p, s, m = row["profile"], row["seed"], row["policy"]
        before, after = (sum(x[key] for x in row["steps"]) for key in ("before_us", "after_us"))
        if len(row["steps"]) != 4 or (before, after) != (row["before_us"], row["after_us"]):
            raise ValueError("different application")
        a = points[p, s, m, 16]
        flat = dict(
            profile=p,
            seed=s,
            policy=m,
            before_us=before,
            after_us=after,
            projected_speed=before / after,
            saving_us=before - after,
            erase_fraction=max(0, 1 - after / before),
        )
        for n in comparison.HORIZONS:
            price = comparison.worker(a, n)
            bill = payback(price, before, after)
            if bill["calls"] != invocations.first(price, before - after):
                raise ValueError("floating point affected a recorded graph threshold")
            if n is None or n == 1:
                equivalent(bill, row["target" if n is None else "cold"])
            flat["calls_" + comparison.price_name(n)] = bill["calls"]
        data.append(flat)
    stats = {}
    for mode in (f.CANDIDATE, *f.AGENTS):
        subset = [r for r in data if r["policy"] == mode]
        if len(subset) != 23:
            raise ValueError("missing application scenario")
        ans = dict(
            improved=sum(r["saving_us"] > 0 for r in subset),
            geometric_speed=geomean(r["projected_speed"] for r in subset),
            median_break_even_fusion=st.median(r["erase_fraction"] for r in subset),
        )
        for n in comparison.HORIZONS:
            key = "calls_" + comparison.price_name(n)
            calls = sorted(r[key] for r in subset if r[key] is not None)
            ans[key] = dict(
                finite=len(calls),
                median_finite=st.median(calls) if calls else None,
                median_all=calls[11] if len(calls) >= 12 else None,
            )
        stats[mode] = ans
    return data, stats


def analyze(points, rows, apps, journal, stops, proof, *, repetitions=f.REPS):
    priced, contrasts = comparison.matrix(points)
    mixed = comparison.bridge(points)
    bill = meter(journal, points, stops)
    goals = comparison.scoreboard(points, contrasts, mixed, bill["complete_meter"])
    intervals = comparison.uncertainty(points, repetitions=repetitions)
    groups = strata(rows)
    paybacks, mix = applications(apps, points)
    frontier = {
        comparison.price_name(n): sum(
            p["frontier"] for p in priced if p["archive"] == comparison.price_name(n)
        )
        for n in comparison.HORIZONS
    }
    continuation = stop_stats(stops)
    if continuation["extra_attempts"] + goals["by_policy"][f.CANDIDATE]["trials"] != 23 * 24 * 16:
        raise ValueError("incomplete continuation ledger")
    for cap in f.CAPS:
        for accepted in (True, False):
            recorded = [
                x
                for x in proof["nominations"]
                if x["search"] and x["accepted"] is accepted and x["checkpoint"] == cap
            ]
            counts = sum(
                p["accepted"] if accepted else p["offers"] - p["accepted"]
                for p in points.values()
                if p["checkpoint"] == cap
            )
            if len(recorded) != 1 or recorded[0]["offers"] != counts:
                raise ValueError("not all submissions were built")
    result = dict(
        scope="retrospective completion on already-open simulation draws",
        gpu_action="keep",
        draws=23,
        policies=17,
        trajectories=391,
        points=len(points),
        prices=len(priced),
        frontier=frontier,
        checks=proof,
        accounts=bill,
        goals=goals,
        uncertainty=intervals,
        stopping=continuation,
        applications=mix,
    )
    files = {
        "points": priced,
        "comparisons": contrasts,
        "bridge": mixed,
        "groups": groups,
        "application": paybacks,
        "stopping": stops,
    }
    return result, files


def reproduce(root, dest, *, full=False):
    journal = collect.verify(root)
    proof = rebuild.review(root, full=full)
    with registered(), register():
        points, rows, apps = evidence.audit_points(root)
    stops = evidence.audit_stops(root, replay=full)
    report, files = analyze(points, rows, apps, journal, stops, proof)
    files["losses"], report["task_contrasts"] = losses.compare_all(
        root, points, report["uncertainty"]["draw"]
    )
    dest.mkdir(exist_ok=False, parents=True)
    for name, records in files.items():
        table(dest / (name + ".csv"), records)
    save(dest / "application.json", apps)
    pack(dest / "decisions.json.gz", rows)
    # Write the completion marker last. The reader verifies every file.
    save(dest / "summary.json", dict(lock=root, **report))
    return report


def complete_files(folder):
    expected = {
        "summary.json",
        "decisions.json.gz",
        "application.json",
        "application.csv",
        "groups.csv",
        "points.csv",
        "comparisons.csv",
        "bridge.csv",
        "stopping.csv",
        "losses.csv",
    }
    if not folder.is_dir() or {p.name for p in folder.iterdir()} != expected:
        raise ValueError("missing or surplus comparison outputs")


def verify(folder=f.OUT, *, full=False):
    complete_files(folder)
    root = f.check()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dest = Path(tmp) / "report"
        result = reproduce(root, dest, full=full)
        if {p.name for p in dest.iterdir()} != {p.name for p in folder.iterdir()}:
            raise ValueError("missing or surplus comparison outputs")
        for p in dest.iterdir():
            ref = folder / p.name
            if p.suffix == ".gz":
                equivalent(recount.read(p), recount.read(ref))
            elif p.read_bytes() != ref.read_bytes():
                raise ValueError("different output " + p.name)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for generated tables")
    parser.add_argument(
        "--full",
        action="store_true",
        help="also reinterpret the PTX and regenerate the stopping audits",
    )
    args = parser.parse_args()
    if args.out:
        results = reproduce(f.check(), args.out, full=args.full)
    else:
        results = verify(full=args.full)
    print(
        "Draws",
        results["draws"],
        "points",
        results["points"],
        "worker decision",
        results["gpu_action"],
    )
    print("Fastest fixed agent", results["uncertainty"]["draw"]["winner"])
    print("Paired outcomes", results["goals"]["available"]["fastest"])
