"""Reconstruct decisions from raw observations. No trust in a winner flag."""

from __future__ import annotations

import math
import random
import statistics as st

from .core import geomean


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def positive(xs):
    if not xs or not all(numeric(x) and x > 0 for x in xs):
        raise ValueError("bad timing vector")
    return xs


def quantile(xs, q):
    xs = sorted(xs)
    h = q * (len(xs) - 1)
    i = int(h)
    return xs[i] + (h - i) * (xs[min(i + 1, len(xs) - 1)] - xs[i])


def lower_median(xs, alpha=0.05):
    """Exact one-sided order-statistic limit under independent continuous pairs."""
    n = len(xs)
    mass, r = 0, 0
    for i in range(n):
        mass += math.comb(n, i)
        if mass > alpha * 2**n:
            break
        r = i + 1
    return sorted(xs)[r - 1] if r else None


def compare(timing, *, margin=1.03, alpha=0.05, require_vendor=False):
    if require_vendor and "vendor" not in timing:
        raise ValueError("missing vendor baseline")
    gen = positive(timing["generated"])
    if "compiled" not in timing or margin < 1 or not 0 < alpha < 1:
        raise ValueError("missing comparator or invalid gate")
    comparisons = {}
    for name, samples in timing.items():
        if name == "generated":
            continue
        if len(positive(samples)) != len(gen):
            raise ValueError("unpaired measurements")
        ratios = [x / y for x, y in zip(samples, gen)]
        lb = lower_median(ratios, alpha / (len(timing) - 1))
        comparisons[name] = dict(
            median_us=st.median(samples),
            lower=lb,
            ratio=st.median(ratios),
            passes=lb is not None and lb >= margin,
        )
    winner = min(comparisons, key=lambda x: comparisons[x]["median_us"])
    return dict(
        incumbent=winner,
        incumbent_us=comparisons[winner]["median_us"],
        generated_us=st.median(gen),
        comparisons=comparisons,
        passes=all(d["passes"] for d in comparisons.values()),
        pairs=len(gen),
    )


def payback(cost_seconds, old_us, new_us, eligible=True):
    if not numeric(cost_seconds) or cost_seconds < 0:
        raise ValueError("invalid up-front cost")
    positive([old_us, new_us])
    delta = old_us - new_us
    return dict(
        upfront_s=cost_seconds,
        saving_us_per_call=delta,
        calls=math.ceil(cost_seconds * 1e6 / delta) if eligible and delta > 0 else None,
    )


def paired_bootstrap(pairs, statistic=st.fmean, seed=817, draws=2000):
    """Resample independent units supplied by the caller, retaining method pairing."""
    rng = random.Random(seed)
    if not pairs or draws < 1:
        raise ValueError("empty resampling frame")
    draws_ = [statistic(rng.choices(pairs, k=len(pairs))) for _ in range(draws)]
    return [quantile(draws_, q) for q in (0.025, 0.975)]


def suite(rows, n):
    if n <= 0 or len(rows) != n or len({r["task"] for r in rows}) != n:
        raise ValueError("suite must contain every task exactly once")
    if any(type(r["accepted"]) is not bool for r in rows):
        raise ValueError("invalid acceptance flag")
    gains = [r["speed"] if r["accepted"] else 1.0 for r in rows]
    positive(gains)
    return dict(
        speed=geomean(gains),
        coverage=sum(r["accepted"] for r in rows) / n,
        count=n,
        accepted=sum(r["accepted"] for r in rows),
    )


def dominates(a, b):
    axes = ("speed", "coverage", "gpu_seconds", "tokens")
    if any(not numeric(p[k]) for k in axes for p in [a, b]):
        return False
    diff = [(a[k] - b[k]) * (1 if i < 2 else -1) for i, k in enumerate(axes)]
    return min(diff) >= 0 and max(diff) > 0


def joint(a, b):
    """Every condition uses the SAME b. Missing accounting cannot pass."""
    for row in [a, b]:
        if not all(
            numeric(row.get(k)) and row[k] >= 0
            for k in ("speed", "coverage", "gpu_seconds", "tokens")
        ):
            return {"pass": False, "reason": "missing accounting or score"}
        if row["coverage"] > 1 or row["speed"] <= 0:
            raise ValueError("invalid score")
    conditions = {
        "speed": a["speed"] >= b["speed"],
        "coverage": a["coverage"] >= b["coverage"],
        "half_gpu": 2 * a["gpu_seconds"] <= b["gpu_seconds"],
        "half_tokens": 2 * a["tokens"] <= b["tokens"],
    }
    return dict(conditions, **{"pass": all(conditions.values())})
