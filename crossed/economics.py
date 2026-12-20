"""Recompute end-to-end break-even calls for a recorded simulated search."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from atlas.analysis import application
from atlas.archive import load_panel
from atlas.checks import equivalent
from atlas.core import digest, save
from atlas.metrics import numeric, payback

from . import invocations, optimizer


def estimate(graph, archive_s, *, uses=None, incumbent_reduction=0.0, calls=None):
    """Reprice a fixed graph, holding its selected programs and latencies fixed."""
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


def reprice(campaign, verified, *, uses=None, incumbent_reduction=0.0, calls=None):
    raw = load_panel(campaign / "trace.json.gz")
    if digest(raw) != verified["trajectory_sha256"] or verified["gpu_action"] != "keep":
        raise ValueError("campaign changed since verification")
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
    p.add_argument("--calls", type=int, help="number of forward passes for the net projection")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("choose a new report path")
    meta, _ = optimizer.replay(args.campaign)
    result = reprice(
        args.campaign,
        meta,
        uses=args.uses,
        incumbent_reduction=args.incumbent_reduction,
        calls=args.calls,
    )
    if args.out:
        save(args.out, result)
    b = result["projection"]
    print(f"Simulation at cap 16. Search plus archive charge {b['upfront_s']:.3f} worker-seconds.")
    delta = b["saving_us_per_call"]
    print(f"Application time per call changes by {-delta:+.6f} microseconds.")
    print(
        "Break-even calls",
        b["break_even_calls"] if b["break_even_calls"] is not None else "no finite payback",
    )
    if args.calls is not None:
        print(f"Net at {args.calls} calls {b['net_worker_seconds']:+.6f} modeled worker-seconds")
    print("Physical decision is keep")
