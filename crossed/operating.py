"""Select a comparator's checkpoint without mixing costs or changing the transfer policy."""

from __future__ import annotations

import argparse
import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from atlas.core import ROOT, digest, file_hash, read, save
from atlas.metrics import numeric
from scripts.report import table
from stability.inputs import pack, unpack

from . import comparison, spending
from . import frame as f
from .criteria import HORIZONS

OUT = ROOT / "results/operating"
CANDIDATE = (f.CANDIDATE, 16)
POOLS = {
    "at16": tuple((m, 16) for m in f.AGENTS),
    "all_caps": tuple((m, c) for m in f.AGENTS for c in f.CAPS),
    "with_tuners": tuple((m, c) for m in f.EXTENDED for c in f.CAPS),
}
POINTS = (CANDIDATE, *POOLS["with_tuners"])


class TuplePrice(NamedTuple):
    product: int
    accepted: int
    worker: int
    tokens: int
    source: int


def units(x, denominator):
    """Exactly represent all recorded binary floats in a common integer unit."""
    if not numeric(x) or x < 0:
        raise ValueError("invalid operating point")
    a, b = x.as_integer_ratio()
    if denominator % b:
        raise ValueError("lossy scaling")
    return a * (denominator // b)


def encode(prices):
    rows = {(p, s, m, c): prices[p, s, m, c] for p, s in f.DRAWS for m, c in POINTS}
    columns = ("speed", "gpu_seconds", "source_seconds")
    # Denominators are powers of two. The maximum is a common multiple.
    scale = max(v[k].as_integer_ratio()[1] for v in rows.values() for k in columns)
    encoded = {}
    for (p, s, m, c), v in rows.items():
        speed, worker, source = [units(v[k], scale) for k in columns]
        if (
            not speed
            or not worker
            or type(v["accepted"]) is not int
            or not 0 <= v["accepted"] <= 24
            or type(v["tokens"]) is not int
            or v["tokens"] < 0
            or (m == f.CANDIDATE) != (source > 0)
            or (m == f.CANDIDATE and v["tokens"] != 0)
        ):
            raise ValueError("inconsistent study coordinates")
        encoded[p, s, m, c] = TuplePrice(speed, v["accepted"], worker, v["tokens"], source)
    return encoded, scale


def repeated(x, n):
    return TuplePrice(x.product**n, x.accepted * n, x.worker * n, x.tokens * n, x.source * n)


def aggregate(points):
    product = 1
    count = worker = tokens = source = 0
    for speed, n, t, k, s in points:
        product *= speed
        count += n
        worker += t
        tokens += k
        source += s
    return TuplePrice(product, count, worker, tokens, source)


def strongest(points, order):
    # max retains the first occurrence on three exact ties.
    return max(order, key=lambda m: (points[m].product, points[m].accepted, -points[m].worker))


def bits(a, b, horizon=None):
    if horizon is None:
        half = 2 * a.worker <= b.worker
    else:
        if type(horizon) is not int or horizon < 1:
            raise ValueError("invalid archive sharing")
        half = 2 * (a.worker * horizon + a.source) <= b.worker * horizon + b.source
    return (
        (a.product >= b.product)
        | ((a.accepted >= b.accepted) << 1)
        | (half << 2)
        | ((2 * a.tokens <= b.tokens) << 3)
    )


def column(x):
    return f"{x[0]}@{x[1]}"


def report_one(a, b, h, scale, n):
    aa = a.worker if h is None else a.worker + a.source / h
    bb = b.worker if h is None else b.worker + b.source / h
    verdict = bits(a, b, h)
    return dict(
        speed_ratio=(a.product / b.product) ** (1 / n),
        coverage_gap=(a.accepted - b.accepted) / (n * 24),
        worker_ratio=aa / bb,
        candidate_s=aa / (scale * n),
        reference_s=bb / (scale * n),
        reference_tokens=b.tokens / n,
        token_ratio=a.tokens / b.tokens if b.tokens else None,
        speed=bool(verdict & 1),
        admissions=bool(verdict & 2),
        half_time=bool(verdict & 4),
        half_tokens=bool(verdict & 8),
        joint=verdict == 15,
    )


def resample(rows, weights, indexes, winners):
    # The same multiplicity applies to all methods and all axes in a draw.
    by_method = {m: [repeated(r[m], n) for r, n in zip(rows, weights, strict=True)] for m in POINTS}
    trials = {k: [] for k in POOLS}
    for sample in indexes:
        sums = {m: aggregate(g[i] for i in sample) for m, g in by_method.items()}
        a = sums[CANDIDATE]
        for name, methods in POOLS.items():
            lead = strongest(sums, methods)
            trials[name].append([column(lead), bits(a, sums[winners[name]]), bits(a, sums[lead])])
    return trials


def evaluate(prices, primary, *, repetitions=f.REPS):
    points, scale = encode(prices)
    draws = [{m: points[p, s, *m] for m in POINTS} for p, s in f.DRAWS]
    indexes = list(comparison.samples(repetitions))
    histogram = Counter(p for p, s in f.DRAWS)
    if tuple(histogram[p] for p in f.PROFILES) != (12, 3, 4, 4):
        raise ValueError("changed cohort")
    if any(Counter(f.DRAWS[i][0] for i in sample) != histogram for sample in indexes):
        raise ValueError("resampling changed a profile count")
    records = []
    output = {}
    trace = dict(indexes=indexes, experiment=digest(primary), samples={})
    for method in ("draw", "profile"):
        weights = [1 if method == "draw" else 12 // histogram[p] for p, s in f.DRAWS]
        n = sum(weights)
        mean = {
            k: aggregate(repeated(r[k], w) for r, w in zip(draws, weights, strict=True))
            for k in POINTS
        }
        winners = {name: strongest(mean, methods) for name, methods in POOLS.items()}
        first = winners["at16"]
        before = primary["uncertainty"][method]
        if first != (before["winner"], 16):
            raise ValueError("four-agent ranking differs")
        a = mean[CANDIDATE]
        for k in POOLS["with_tuners"]:
            for h in HORIZONS:
                x = report_one(a, mean[k], h, scale, n)
                successes = sum(bits(r[CANDIDATE], r[k], h) == 15 for r in draws)
                records.append(
                    dict(
                        weighting=method,
                        policy=k[0],
                        checkpoint=k[1],
                        archive=comparison.price_name(h),
                        paired_passes=successes,
                        **x,
                    )
                )
                if k in POOLS["at16"]:
                    if (
                        successes
                        != primary["goals"][comparison.price_name(h)]["by_agent"][k[0]]["joint"]
                    ):
                        raise ValueError("paired pass counts changed")
                    if h in (None, 1):
                        ref = before["warm" if h is None else "cold"][k[0]]
                        if any(x[u] != v for u, v in ref.items()):
                            raise ValueError("aggregate decision changed")
                    if h is None:
                        for field, value in before["ratios"][k[0]].items():
                            if not math.isclose(x[field], value, abs_tol=1e-14, rel_tol=1e-14):
                                raise ValueError("aggregate effect changed")
        trials = resample(draws, weights, indexes, winners)
        trace["samples"][method] = trials
        result = {}
        for name, options in POOLS.items():
            k = winners[name]
            leaders = [strongest(r, options) for r in draws]
            counts = {}
            for horizon in HORIZONS:
                fixed = sum(bits(r[CANDIDATE], r[k], horizon) == 15 for r in draws)
                per_draw = sum(
                    bits(r[CANDIDATE], r[j], horizon) == 15
                    for r, j in zip(draws, leaders, strict=True)
                )
                counts[comparison.price_name(horizon)] = dict(fixed=fixed, per_draw=per_draw)
            sample = trials[name]
            chosen = dict(Counter(x[0] for x in sample))
            if name == "at16" and repetitions == f.REPS:
                saved = {column((k, 16)): v for k, v in before["reselected_counts"].items()}
                if chosen != saved:
                    raise ValueError("baseline rankings differ in the bootstrap")
            result[name] = dict(
                reference=column(k),
                available=report_one(a, mean[k], None, scale, n),
                paired_passes=counts,
                draw_leaders=[column(m) for m in leaders],
                reselected=chosen,
                fixed_passes=sum(x[1] == 15 for x in sample),
                reselected_passes=sum(x[2] == 15 for x in sample),
            )
        output[method] = result
    return (
        dict(
            scope="retrospective checkpoint sensitivity with fixed transfer decisions",
            candidate=column(CANDIDATE),
            weights=output,
            repetitions=repetitions,
            trace=digest(trace),
            gpu_action="keep",
        ),
        records,
        trace,
    )


def build(out):
    if out.exists():
        raise FileExistsError("choose a fresh destination")
    prices = spending.data(f.OUT)
    primary = read(f.OUT / "summary.json")
    if primary["lock"] != f.check():
        raise ValueError("unbound cohort")
    data, rows, raw = evaluate(prices, primary)
    out.mkdir(parents=True, exist_ok=False)
    pack(out / "samples.json.gz", raw)
    table(out / "contrasts.csv", rows)
    save(out / "summary.json", data)
    return data


def verify():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        generated = Path(d) / "report"
        data = build(generated)
        for path in ("summary.json", "contrasts.csv"):
            if file_hash(OUT / path) != file_hash(generated / path):
                raise ValueError("changed checkpoint comparison")
        if digest(unpack(OUT / "samples.json.gz")) != data["trace"]:
            raise ValueError("changed joint bootstrap")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary = build(args.out) if args.out else verify()
    for name, v in summary["weights"]["draw"].items():
        print(name, v["reference"], v["fixed_passes"], v["reselected_passes"])
