"""Separate work done by each worker from launch time and model sampler charges."""

from __future__ import annotations

import argparse
import math
import tempfile
from collections import defaultdict
from pathlib import Path

from atlas.checks import equivalent, receipt_check, validate_accounting
from atlas.core import ROOT, read, save
from atlas.ledger import ledger
from atlas.metrics import numeric
from followup.experiment import BILLING
from scripts import recount, recovery
from scripts.report import table
from stability.inputs import table as read_table

from . import frame as f
from .collect import JOURNAL, RECEIPTS
from .evidence import episode

OUT = ROOT / "results/crossed-costs"
PREP = {"references", "probe_references"}


def split(run, receipts):
    bill = dict(run, policy=BILLING.get(run["policy"], run["policy"]))
    ids = receipt_check(bill, receipts)
    validate_accounting(bill)
    events = ledger(bill, receipts)
    if any(
        e["first_checkpoint"] not in f.CAPS
        or type(e["worker"]) is not int
        or e["worker"] < 0
        or not numeric(e["modeled_gpu_seconds"])
        or e["modeled_gpu_seconds"] < 0
        for e in events
    ):
        raise ValueError("incomplete worker metadata")
    if {e["receipt"] for e in events if e["kind"] == "proposal"} != ids:
        raise ValueError("inconsistent call list")
    for cap in f.CAPS:
        rows = [e for e in events if e["first_checkpoint"] <= cap]
        target = [e for e in rows if e["kind"] not in ("source_archive", "proposal")]
        model = [e for e in rows if e["kind"] == "proposal"]
        fees = [e for e in target if e["kind"] not in PREP and e["kind"] != "confirm_and_score"]
        trial_builds = [e for e in run["probes"]]
        gates = []
        for fam in run["families"]:
            for t in fam["tasks"]:
                trial_builds.extend(e for e in t["history"] if e["round"] <= cap)
                gates.extend(e for e in t["confirmations"] if e["checkpoint"] <= cap)
        if len(fees) != len(trial_builds) or sum(
            e["kind"] == "confirm_and_score" for e in target
        ) != len(gates):
            raise ValueError("incomplete stage attribution")
        buckets = defaultdict(list)
        for e in target:
            buckets[e["worker"]].append(e)

        def price(rows):
            return math.fsum(e["modeled_gpu_seconds"] for e in rows)

        def wall(vectors):
            return math.fsum(t for v in vectors.values() for t in v) * 1e-6

        preparation = price(e for e in target if e["kind"] in PREP)
        compile_search = math.fsum(e["compile_s"] for e in trial_builds)
        launch_search = math.fsum(wall(e["timing_us"]) for e in trial_builds if not e["failed"])
        compile_gate = math.fsum(b["compile_s"] for g in gates for b in g["checks"])
        launch_gate = math.fsum(wall(b["timing_us"]) for g in gates for b in g["checks"])
        scoring = math.fsum(wall(g["score_us"]) for g in gates)
        total = price(target)
        recount.close(
            total,
            preparation + compile_search + launch_search + compile_gate + launch_gate + scoring,
            "unpriced stage",
        )
        failure = price(e for e in fees if e["failed"])
        recount.close(
            failure,
            math.fsum(e["compile_s"] for e in trial_builds if e["failed"]),
            "failed build charge",
        )
        per_worker = [
            dict(
                worker=k,
                target_worker_s=price(v),
                failed=sum(e["failed"] for e in v),
                failed_s=price(e for e in v if e["failed"]),
                entries=len(v),
            )
            for k, v in sorted(buckets.items())
        ]
        recount.close(
            total, math.fsum(x["target_worker_s"] for x in per_worker), "worker total changed"
        )
        result = dict(
            checkpoint=cap,
            worker_ids=len(per_worker),
            attempts=len(fees),
            failures=sum(e["failed"] for e in fees),
            confirmations=len(gates),
            source_s=price(e for e in rows if e["kind"] == "source_archive"),
            preparation_s=preparation,
            discovery_build_s=compile_search,
            discovery_launch_s=launch_search,
            confirmation_build_s=compile_gate,
            confirmation_launch_s=launch_gate,
            score_s=scoring,
            target_worker_s=total,
            target_worker_h=total / 3600,
            failed_build_s_included=failure,
            calls=len(model),
            input_tokens=sum(e["input_tokens"] for e in model),
            sampled_including_eos=sum(e["sampled_including_eos"] for e in model),
            reasoning_in_sampled=sum(e["reasoning_in_sampled"] for e in model),
            logical_tokens=sum(e["tokens"] for e in model),
            logical_inference_s=math.fsum(e["cpu_inference_wall_s"] for e in model),
        )
        if (
            result["input_tokens"] + result["sampled_including_eos"] != result["logical_tokens"]
            or not 0 <= result["reasoning_in_sampled"] <= result["sampled_including_eos"]
        ):
            raise ValueError("inconsistent reasoning or sampler charges")
        yield result, per_worker


def aggregate(records):
    final = [r for r in records if r["checkpoint"] == 16]
    fields = (
        "attempts",
        "failures",
        "confirmations",
        "calls",
        "input_tokens",
        "sampled_including_eos",
        "reasoning_in_sampled",
        "logical_tokens",
    )
    total = {key: sum(r[key] for r in final) for key in fields}
    for k in (
        "target_worker_s",
        "target_worker_h",
        "failed_build_s_included",
        "logical_inference_s",
        "preparation_s",
        "discovery_build_s",
        "discovery_launch_s",
        "confirmation_build_s",
        "confirmation_launch_s",
        "score_s",
    ):
        total[k] = math.fsum(r[k] for r in final)
    total["worker_fraction_in_launches"] = (
        math.fsum(total[k] for k in ("discovery_launch_s", "confirmation_launch_s", "score_s"))
        / total["target_worker_s"]
    )
    total["maximum_worker_ids"] = max(r["worker_ids"] for r in final)
    return total


def interruption_ledger(root, summary):
    """Retain the logical comparison, then charge every restart as a separate sensitivity."""
    prior = recovery.bounds()
    additions = summary["new_execution"]
    extras = []
    for event in prior["affected"]:
        p = {"adaptive": "H100", "ada": "RTX 4090"}[event["study"]]
        extras.append(
            dict(
                profile=p,
                seed=event["seed"],
                policy=event["policy"],
                checkpoint=event["checkpoint"],
                category="historical reserve",
                tokens=event["reserve_tokens"],
                known_cpu_s=None,
            )
        )
    ids = {}
    for p, s, m in f.cells(additions=True):
        if m != "oe_database":
            continue
        run = episode((p, s, m), root)
        for fam in run["families"]:
            for q in fam["requests"]:
                key = (run["device"], s, m, q["key"])
                if key in ids:
                    raise ValueError("ambiguous restart ownership")
                ids[key] = q
    repeated = 0
    replay_price = 0.0
    blocks = set()
    active = set()
    for event in read(JOURNAL)["events"]:
        key = tuple(event[k] for k in ("device", "seed", "policy", "key"))
        req = ids[key]
        marker = event["outcome"]
        if marker in ("ok", "recovered"):
            if key not in active:
                active.add(key)
                continue
            if not event["cache_hit"]:
                raise ValueError("duplicate uncached receipt")
            category = "restart replay"
            tokens = req["tokens"]
            replay_price += req["elapsed_s"]
            repeated += 1
        elif marker in ("failed", "interrupted"):
            if event["cache_hit"]:
                category = "cache read interruption"
                tokens = 0
            else:
                category = "new reserve"
                usage = read(RECEIPTS / (event["key"] + ".json"))["usage"]
                tokens = usage["input"] + 3
                blocks.add((event["index"], event["key"], tokens))
        else:
            raise ValueError("pending call")
        extras.append(
            dict(
                profile="H100",
                seed=event["seed"],
                policy=event["policy"],
                checkpoint=req["checkpoint"],
                category=category,
                tokens=tokens,
                known_cpu_s=event["elapsed_s"],
            )
        )
    exposures = {(x["index"], x["key"], x["reserve"]) for x in additions["exposure"]}
    if (
        active != set(ids)
        or repeated != additions["calls_replayed_after_restart"]
        or blocks != exposures
        or sum(x[-1] for x in blocks) != additions["token_reserve"]
    ):
        raise ValueError("restart accounting does not balance")
    replayed = sum(x["tokens"] for x in extras if x["category"] == "restart replay")
    reserves = sum(x["tokens"] for x in extras if "reserve" in x["category"])
    logical = summary["all_targets"]["logical_tokens"]
    if (
        reserves
        != summary["project_recorded_optimizer_calls_including_pilots_and_separate_repeat"][
            "reserve"
        ]
    ):
        raise ValueError("omitted an interrupted start")
    return dict(
        rows=extras,
        restart_replay_calls=repeated,
        restart_replay_tokens=replayed,
        restart_inference_s_at_receipt_prices=replay_price,
        uncached_reserve_tokens=reserves,
        target_logical_tokens=logical,
        targets_with_restart_replays_and_reserves=logical + reserves + replayed,
        project_search_tokens_with_restart_replays_and_reserves=summary[
            "project_search_logical_tokens"
        ]
        + reserves
        + replayed,
        new_unrecovered_elapsed=additions["missing_runtime"],
        prior_interrupted=len(prior["affected"]),
        metering_complete=not extras and bool(summary["complete_meter"]),
    )


def apply_extra(line, rows):
    key = (line["profile"], line["seed"], line["policy"])
    due = [
        x
        for x in rows
        if (x["profile"], x["seed"], x["policy"]) == key and x["checkpoint"] <= line["checkpoint"]
    ]
    return sum(x["tokens"] for x in due)


def build(dest):
    root = f.check()
    available = [r for r in read_table(f.OUT / "points.csv") if r["archive"] == "available"]
    prices = {
        (r["profile"], int(r["seed"]), r["policy"], int(r["checkpoint"])): r for r in available
    }
    if len(available) != len(prices) or len(prices) != 1173:
        raise ValueError("wrong price grid")
    billed = []
    workers = []
    for cell in f.cells():
        p, s, m = cell
        run = episode(cell, root)
        folder = f.locate(*cell)[0]
        label = dict(profile=p, seed=s, policy=m)
        for row, events in split(run, folder / "receipts"):
            cap = row["checkpoint"]
            actual = prices.pop((*cell, cap))
            for k, q in (
                ("target_worker_s", "gpu_seconds"),
                ("source_s", "source_seconds"),
                ("attempts", "attempts"),
                ("failures", "failed"),
                ("logical_tokens", "tokens"),
                ("calls", "model_calls"),
                ("logical_inference_s", "inference_wall_s"),
            ):
                recount.close(row[k], float(actual[q]), "mismatch with comparison " + q)
            billed.append(dict(label, **row))
            workers.extend(dict(label, checkpoint=cap, **entry) for entry in events)
    if prices:
        raise ValueError("unbilled operating point")
    summary = read(f.OUT / "summary.json")["accounts"]
    interrupted = interruption_ledger(root, summary)
    for row in billed:
        row["restart_and_reserve_tokens"] = apply_extra(row, interrupted["rows"])
        row["with_restarts_and_reserves"] = (
            row["logical_tokens"] + row["restart_and_reserve_tokens"]
        )
    if (
        sum(r["with_restarts_and_reserves"] for r in billed if r["checkpoint"] == 16)
        != interrupted["targets_with_restart_replays_and_reserves"]
    ):
        raise ValueError("unpriced model event")
    totals = aggregate(billed)
    prior = summary["all_targets"]
    for a, b in (
        ("attempts", "attempts"),
        ("logical_tokens", "logical_tokens"),
        ("failures", "failures"),
        ("calls", "logical_calls"),
        ("target_worker_s", "modeled_worker_s"),
    ):
        recount.close(totals[a], prior[b], "aggregate mismatch")
    result = dict(
        lock=root,
        scope="simulated target bills at 16, including all earlier work",
        total=totals,
        interruptions=interrupted,
        policies={m: aggregate([r for r in billed if r["policy"] == m]) for m in f.MODES},
        archive_once_s=summary["archive_s"],
        additional_development_s=summary["selection_s"],
        physical_allocation_hours=None,
    )
    dest.mkdir(parents=True, exist_ok=False)
    table(dest / "stages.csv", billed)
    table(dest / "workers.csv", workers)
    save(dest / "summary.json", result)
    return result


def check():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dest = Path(tmp) / "audit"
        fresh = build(dest)
        equivalent(fresh, read(OUT / "summary.json"))
        for name in ("workers.csv", "stages.csv"):
            if (dest / name).read_bytes() != (OUT / name).read_bytes():
                raise ValueError("worker breakdown changed")
        return fresh


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="new output directory")
    args = p.parse_args()
    report = build(args.out) if args.out else check()
    print(report["total"])
