"""Recompute end-to-end break-even calls for a recorded simulated search."""

from __future__ import annotations

import argparse
import math
import random
import statistics as st
from pathlib import Path

from atlas.analysis import application
from atlas.archive import load_panel
from atlas.checks import equivalent
from atlas.core import digest, save
from atlas.metrics import numeric, payback, positive

from . import invocations, optimizer


def validate_terms(archive_s, uses, incumbent_reduction, calls):
    if uses is not None and (type(uses) is not int or uses < 1):
        raise ValueError("expected a positive deployment count or an available archive")
    if calls is not None and (type(calls) is not int or calls < 0):
        raise ValueError("invocation count must be a nonnegative integer")
    if (
        not numeric(archive_s)
        or archive_s < 0
        or not numeric(incumbent_reduction)
        or not 0 <= incumbent_reduction < 100
    ):
        raise ValueError("invalid archive cost or percentage reduction")


def estimate(graph, archive_s, *, uses=None, incumbent_reduction=0.0, calls=None):
    """Reprice a fixed graph, holding its selected programs and latencies fixed."""
    validate_terms(archive_s, uses, incumbent_reduction, calls)
    before = graph["before_us"]
    after = graph["after_us"]
    target = graph["target"]["upfront_s"]
    equivalent(payback(target, before, after), graph["target"])
    equivalent(payback(target + archive_s, before, after), graph["cold"])
    revised = before * (1.0 - incumbent_reduction / 100)
    threshold = 100 * max(0.0, 1.0 - after / before)
    charge = archive_s / uses if uses else 0.0
    cost = payback(target + charge, revised, after, eligible=incumbent_reduction < threshold)
    if incumbent_reduction >= threshold and cost["saving_us_per_call"] > 0:
        # At an exactly entered boundary, a rounded product can differ by one ULP.
        if not math.isclose(revised, after, rel_tol=1.0e-14):
            raise ArithmeticError("inconsistent break-even price")
        cost["saving_us_per_call"] = 0.0
    cost["calls"] = invocations.first(cost["upfront_s"], cost["saving_us_per_call"])
    remaining = (
        invocations.net(cost["upfront_s"], cost["saving_us_per_call"], calls)
        if calls is not None
        else None
    )
    if remaining is not None and not math.isfinite(remaining):
        raise ValueError("unrepresentable invocation count")
    return dict(
        archive_deployments=uses,
        archive_charge_s=charge,
        search_s=target,
        upfront_s=cost["upfront_s"],
        incumbent_reduction_pct=incumbent_reduction,
        incumbent_us=revised,
        selected_us=after,
        erase_gain_pct=threshold,
        saving_us_per_call=cost["saving_us_per_call"],
        break_even_calls=cost["calls"],
        requested_calls=calls,
        net_worker_seconds=remaining,
    )


def score_medians(block, indices):
    med = {name: st.median(times[j] for j in indices) for name, times in block.items()}
    return min(med["compiled"], med["vendor"]), med["generated"]


def score_range(block, upfront, reduction):
    """Resample complete triplets, reselecting the faster reference per replicate."""
    rng = random.Random(112601)
    values = []
    for _ in range(2000):
        old, new = score_medians(block, rng.choices(range(41), k=41))
        saved = old * (1 - reduction / 100) - new
        n = invocations.first(upfront, saved)
        if n is not None:
            values.append(n)
    values.sort()

    def quantile(position):
        return values[position - 1] if len(values) >= position else None

    return dict(
        resamples=2000,
        seed=112601,
        finite=len(values),
        low=quantile(50),
        median=quantile(1000),
        high=quantile(1950),
        scope="conditional on admission and cost, paired score triplets, null is infinity",
    )


def task_cost(raw, name, checkpoint, *, uses=None, incumbent_reduction=0.0, calls=None):
    """A single task must repay the whole suite if it is the only kernel invoked."""
    budget = checkpoint["gpu_seconds"]
    archive = checkpoint["source_seconds"]
    validate_terms(archive, uses, incumbent_reduction, calls)
    matches = [
        (item, group)
        for group in raw["families"]
        for item in group["tasks"]
        if item["task"] == name
    ]
    if len(matches) != 1 or not numeric(budget) or budget <= 0:
        raise ValueError("expected one of the 24 task IDs and a complete suite charge")
    task, family = matches[0]
    [row] = [q for q in family["reports"] if q["task"] == name and q["checkpoint"] == 16]
    details = dict(
        task=name,
        operator=family["op"],
        acquisition=task["history"][0]["action"],
        first_schedule=task["history"][0]["code"],
        attempts=row["attempts"],
        selection=row["winner"],
        cost_scope="entire suite attributed to this task alone",
    )
    if not row["accepted"]:
        if row["winner"] != "incumbent" or row["speed"] != 1:
            raise ValueError("inconsistent fallback")
        extra = archive / uses if uses else 0.0
        return dict(
            task=details,
            score_range=None,
            projection=dict(
                archive_deployments=uses,
                archive_charge_s=extra,
                search_s=budget,
                upfront_s=budget + extra,
                incumbent_reduction_pct=incumbent_reduction,
                incumbent_us=None,
                selected_us=None,
                erase_gain_pct=0.0,
                saving_us_per_call=0.0,
                break_even_calls=None,
                requested_calls=calls,
                net_worker_seconds=-(budget + extra) if calls is not None else None,
            ),
        )
    [gate] = [q for q in task["confirmations"] if q["checkpoint"] == 16]
    block = gate["score_us"]
    if (
        gate["code"] != row["winner"]
        or row["offered"] != row["winner"]
        or gate["accepted"] is not True
        or len(gate["checks"]) != 2
        or not all(q["comparison"]["passes"] is True for q in gate["checks"])
        or set(block) != {"vendor", "compiled", "generated"}
        or any(len(positive(t)) != 41 for t in block.values())
    ):
        raise ValueError("missing or inconsistent task measurement")
    before, after = score_medians(block, range(41))
    if not before / after == gate["speed"] == row["speed"]:
        raise ValueError("different task score")
    graph = dict(
        before_us=before,
        after_us=after,
        target=payback(budget, before, after),
        cold=payback(budget + archive, before, after),
    )
    bill = estimate(graph, archive, uses=uses, incumbent_reduction=incumbent_reduction, calls=calls)
    details.update(score_triplets=41, before_us=before, after_us=after)
    return dict(
        task=details,
        projection=bill,
        score_range=score_range(block, bill["upfront_s"], incumbent_reduction),
    )


def reprice(campaign, verified, *, uses=None, incumbent_reduction=0.0, calls=None, task=None):
    raw = load_panel(campaign / "trace.json.gz")
    if digest(raw) != verified["trajectory_sha256"] or verified["gpu_action"] != "keep":
        raise ValueError("campaign changed since verification")
    if task is not None:
        detail = task_cost(
            raw,
            task,
            verified["checkpoints"]["16"],
            uses=uses,
            incumbent_reduction=incumbent_reduction,
            calls=calls,
        )
        return dict(
            scope="simulation, kernel only with full search cost, conditional on selection",
            gpu_action="keep",
            allocation_gpu_hours=None,
            trajectory=verified["trajectory_sha256"],
            **detail,
        )
    sc = optimizer.scenario(verified["descriptor"], verified["seed"])
    graph = application(raw, sc, 16)
    full = verified["checkpoints"]["16"]
    equivalent(full["gpu_seconds"], graph["target"]["upfront_s"])
    bill = estimate(
        graph,
        full["source_seconds"],
        uses=uses,
        incumbent_reduction=incumbent_reduction,
        calls=calls,
    )
    return dict(
        scope="simulation of fixed four-stage graph, no retuning",
        gpu_action="keep",
        allocation_gpu_hours=None,
        trajectory=verified["trajectory_sha256"],
        graph=graph,
        projection=bill,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument(
        "--uses", type=int, help="deployments sharing one new archive, omit if already available"
    )
    p.add_argument(
        "--incumbent-reduction",
        type=float,
        default=0,
        help="hypothetical reduction in incumbent time, percent",
    )
    p.add_argument("--calls", type=int, help="number of calls for the net projection")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--task", help="attribute all search work to this task ID instead of the serial graph"
    )
    args = p.parse_args()
    if args.out and (
        args.out.exists() or args.out.resolve().is_relative_to(args.campaign.resolve())
    ):
        p.error("choose a new report path")
    meta, _ = optimizer.replay(args.campaign)
    result = reprice(
        args.campaign,
        meta,
        uses=args.uses,
        incumbent_reduction=args.incumbent_reduction,
        calls=args.calls,
        task=args.task,
    )
    if args.out:
        save(args.out, result)
    b = result["projection"]
    print(f"Simulation at cap 16. Search plus archive charge {b['upfront_s']:.3f} worker-seconds.")
    delta = b["saving_us_per_call"]
    if args.task:
        print(args.task, result["task"]["selection"])
        if result["score_range"] is None:
            print("Fallback contributes no recurring saving.")
        else:
            print(f"Kernel time per call changes by {-delta:+.6f} microseconds.")
            q = result["score_range"]
            print(
                f"Conditional 95% range in calls [{q['low'] or 'infinity'}, {q['high'] or 'infinity'}]."
            )
    else:
        print(f"Application time per call changes by {-delta:+.6f} microseconds.")
    print(
        "Break-even calls",
        b["break_even_calls"] if b["break_even_calls"] is not None else "no finite payback",
    )
    if args.calls is not None:
        print(f"Net at {args.calls} calls {b['net_worker_seconds']:+.9g} modeled worker-seconds")
    print("Physical decision is keep")
