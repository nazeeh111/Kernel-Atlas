"""Check a proposed dispatch against one paired external resource statement.

This is a read-only accounting check. It neither submits GPU jobs nor certifies
the provider's measurements. The service must enforce the quoted maximum.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from atlas.core import digest, save
from challenge.chooser import CAPS
from scripts import batch
from scripts.import_panel import unique


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def count(v, *, positive=False):
    check(type(v) is int and v >= int(positive), "expected integer counter")
    return v


def identifier(v):
    check(
        type(v) is str and bool(v.strip()) and v == v.strip() and v.isprintable(),
        "bad identifier",
    )
    return v


def fields(data, expected):
    check(
        type(data) is dict and set(data) == set(expected),
        "incomplete or unrecognized resource fields",
    )


def allocated(intervals):
    """Intervals for one GPU worker cannot overlap. Different workers add."""
    if intervals is None:
        return None
    check(type(intervals) is list, "expected a complete list of reservations")
    workers = {}
    for r in intervals:
        fields(r, ("worker", "start_ns", "end_ns"))
        start = count(r["start_ns"])
        stop = count(r["end_ns"])
        check(stop > start, "unfinished or empty GPU interval")
        workers.setdefault(identifier(r["worker"]), []).append((start, stop))
    total = 0
    for spans in workers.values():
        last = 0
        for start, stop in sorted(spans):
            check(start >= last, "overlapping reservations for one worker")
            total += stop - start
            last = stop
    return total


def inference(calls):
    if calls is None:
        return None
    check(type(calls) is list, "expected a complete list of inference calls")
    seen = set()
    prompt = generated = reasoning = failures = replays = 0
    for row in calls:
        fields(row, ("id", "outcome", "input", "sampled", "reasoning_in_sampled"))
        name = identifier(row["id"])
        check(name not in seen, "repeated logical invocation")
        seen.add(name)
        status = row["outcome"]
        check(
            status in ("completed", "failed", "abandoned", "replayed"),
            "unknown outcome",
        )
        failures += status in ("failed", "abandoned")
        replays += status == "replayed"
        if any(row[k] is None for k in ("input", "sampled", "reasoning_in_sampled")):
            return None
        i = count(row["input"])
        o = count(row["sampled"])
        r = count(row["reasoning_in_sampled"])
        check(r <= o, "reasoning must be included in sampled tokens")
        check(
            status not in ("completed", "replayed") or i + o > 0, "unmetered completion"
        )
        prompt += i
        generated += o
        reasoning += r
    return {
        "calls": len(seen),
        "failed_or_abandoned": failures,
        "replayed": replays,
        "input": prompt,
        "sampled": generated,
        "reasoning_in_sampled": reasoning,
        "total": prompt + generated,
    }


def blank(request, result):
    """Bind the price request to the exact suite, paid prefix and next kernel."""
    check(result["next"] is not None, "no remaining proposal")
    scope = digest([request["device"], request["tasks"], CAPS[-1]])
    return {
        "schema": 1,
        "policy": result["policy"],
        "prefix": digest(request),
        "ticket": result["next"]["ticket"],
        "reference": {
            "scope": scope,
            "method": None,
            "point": None,
            "cap": CAPS[-1],
            "allocations": None,
            "inference": None,
        },
        "paid": {"allocations": None, "inference": None},
        "next_max": {"worker_ns": None, "tokens": None},
        "reserved": {"worker_ns": None, "tokens": None},
    }


def bound(v, *, next_step=False):
    fields(v, ("worker_ns", "tokens"))
    duration = v["worker_ns"]
    tokens = v["tokens"]
    return (
        None if duration is None else count(duration, positive=next_step),
        None if tokens is None else count(tokens),
    )


def known_floor(request):
    charges = [request["setup_s"], *(r["duration_s"] for r in request["history"])]
    return math.ceil(sum(Fraction(str(v)) for v in charges) * 1_000_000_000)


def inspect(request, result, statement):
    t = blank(request, result)
    fields(statement, t)
    for k in ("policy", "prefix", "ticket", "schema"):
        check(
            type(statement[k]) is type(t[k]) and statement[k] == t[k],
            "statement for a different request",
        )
    ref = statement["reference"]
    paid = statement["paid"]
    fields(ref, t["reference"])
    fields(paid, t["paid"])
    check(
        ref["scope"] == t["reference"]["scope"]
        and type(ref["cap"]) is int
        and ref["cap"] == CAPS[-1],
        "different suite or cap",
    )
    blockers = []
    for k in ("method", "point"):
        if ref[k] is None:
            blockers.append("missing reference " + k)
        else:
            identifier(ref[k])
    reference = allocated(ref["allocations"])
    current = allocated(paid["allocations"])
    old = inference(ref["inference"])
    used = inference(paid["inference"])
    following = bound(statement["next_max"], next_step=True)
    remaining = bound(statement["reserved"])
    floor = known_floor(request)
    if reference is not None:
        check(reference > 0, "reference has no allocation bill")
    if current is not None:
        check(current >= floor, "paid intervals omit preparation or past purchases")
    if used is not None:
        check(used["total"] >= result["tokens"], "paid inference omitted")
    resources = {}
    for j, (k, total, spent) in enumerate(
        (
            ("worker_ns", reference, current),
            (
                "tokens",
                None if old is None else old["total"],
                None if used is None else used["total"],
            ),
        )
    ):
        values = (total, spent, following[j], remaining[j])
        complete = all(v is not None for v in values)
        available = total // 2 if total is not None else None
        proposed = spent + following[j] + remaining[j] if complete else None
        if not complete:
            blockers.append("incomplete " + k)
        elif proposed > available:
            blockers.append("exceeds half " + k)
        resources[k] = {
            "reference": total,
            "paid": spent,
            "limit": available,
            "next_max": following[j],
            "reserved": remaining[j],
            "after_reservation": proposed,
            "headroom": available - proposed if complete else None,
        }
    return {
        "statement_sha256": digest(statement),
        "scope": ref["scope"],
        "reference_cap": ref["cap"],
        "reference_point": ref["point"],
        "reference_method": ref["method"],
        "known_worker_floor_ns": floor,
        "resources": resources,
        "reference_model": old,
        "paid_model": used,
        "fits": not blockers,
        "blockers": blockers,
        "allocation_authenticated": False,
        "physical_savings_verified": None,
    }


def plan(request, statement=None):
    result = batch.step(request)
    if result["next"] is None:
        check(statement is None, "no further discovery to reserve")
        return result, None
    template = blank(request, result)
    budget = inspect(request, result, template if statement is None else statement)
    result["budget"] = budget
    if not budget["fits"]:
        result.update(next=None, phase="withheld")
    return result, template


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument(
        "--meter", type=Path, help="closed ledger and prospective reservation maxima"
    )
    p.add_argument("--out", type=Path, required=True, help="unused destination")
    args = p.parse_args()
    if args.out.exists():
        p.error("preserve the previous decision, choose an unused directory")

    def load(path):
        return json.loads(path.read_text(), object_pairs_hook=unique)

    meter = load(args.meter) if args.meter else None
    if args.meter and meter is None:
        p.error("supply the bound ledger object")
    result, template = plan(load(args.request), meter)
    args.out.mkdir(parents=True, exist_ok=False)
    if template is not None:
        save(args.out / "request-meter.json", template)
    batch.output(args.out, result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "trace"}, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
