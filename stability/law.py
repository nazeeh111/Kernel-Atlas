"""An independent numerical check of the paired two-build admission law.

A triplet's common clock disturbance cancels in both reference ratios. The
candidate's independent shock enters BOTH ratios. Count failures against the
two references jointly, then apply the independent second gate.
"""

from __future__ import annotations

import math
from functools import lru_cache


def trial_cells(vendor, compiled, generated, sigma, *, steps=320):
    if (
        steps < 2
        or steps % 2
        or any(
            not math.isfinite(x) or x <= 0 for x in (vendor, compiled, generated, sigma)
        )
    ):
        raise ValueError("positive finite latencies and noise required")
    gaps = [math.log(t / (generated * 1.03)) / sigma for t in (vendor, compiled)]
    # Integrate conditional probabilities over the candidate-only standard
    # normal shock. The two omitted tails together weigh less than 2e-23.
    cells = [[] for _ in range(4)]
    h = 20 / steps
    for i in range(steps + 1):
        x = -10 + i * h
        weight = 1 if i == 0 or i == steps else 4 if i % 2 else 2
        weight *= h * math.exp(-x * x / 2) / (3 * math.sqrt(2 * math.pi))
        u, v = [(x - m) / math.sqrt(2) for m in gaps]
        pv, fv = math.erfc(u) * 0.5, math.erfc(-u) * 0.5
        pc, fc = math.erfc(v) * 0.5, math.erfc(-v) * 0.5
        # Neither fails, only compiled fails, only vendor fails, both fail.
        for bucket, t in zip(cells, (pv * pc, pv * fc, fv * pc, fv * fc), strict=True):
            bucket.append(weight * t)
    out = tuple(map(math.fsum, cells))
    if abs(math.fsum(out) - 1) > 1e-12 or min(out) < 0:
        raise ArithmeticError("normal quadrature lost mass")
    return out


def admission(cells):
    if (
        len(cells) != 4
        or abs(math.fsum(cells) - 1) > 1e-12
        or any(not 0 <= v <= 1 + 1e-13 for v in cells)
    ):
        raise ValueError("invalid trial probabilities")
    both, c, v, neither = cells
    # The eighth smallest ratio must pass. More than seven failures in either
    # coordinate is irreversible and all such paths can be dropped.
    a = [[0.0] * 8 for _ in range(8)]
    a[0][0] = 1
    for _ in range(31):
        b = [[0.0] * 8 for _ in range(8)]
        for i, row in enumerate(a):
            for j, w in enumerate(row):
                b[i][j] += both * w
                if j < 7:
                    b[i][j + 1] += c * w
                if i < 7:
                    b[i + 1][j] += v * w
                    if j < 7:
                        b[i + 1][j + 1] += neither * w
        a = b
    return min(1.0, math.fsum(map(math.fsum, a)) ** 2)


def probability(times, sigma):
    a = trial_cells(*times, sigma)
    b = trial_cells(*times, sigma, steps=160)
    if max(abs(x - y) for x, y in zip(a, b, strict=True)) > 1e-12:
        raise ArithmeticError("quadrature did not converge")
    return admission(a)


def coverage_match(a, b, probabilities, shared):
    """Pr[admissions A >= admissions B] for two fixed policies.

    The arguments are collections of task/code keys. Keys common to the two
    sides cancel only under shared timing. A missing offer contributes zero.
    """
    left, right = set(a), set(b)
    if shared:
        left, right = left - right, right - left
    dist = {0: 1.0}
    for direction, group in ((1, left), (-1, right)):
        for key in sorted(group):
            q = probabilities[key]
            if not 0 <= q <= 1:
                raise ValueError("bad admission probability")
            out = {}
            for k, w in dist.items():
                out[k] = out.get(k, 0.0) + w * (1 - q)
                out[k + direction] = out.get(k + direction, 0.0) + w * q
            dist = out
    return min(1.0, math.fsum(w for k, w in dist.items() if k >= 0))


@lru_cache(maxsize=8)
def _log_binom(n):
    return tuple(
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        for i in range(n + 1)
    )


def upper_tail(k, n, p):
    """Inclusive binomial tail, used for one-sided Clopper-Pearson inversion."""
    if not 0 <= k <= n or not 0 <= p <= 1:
        raise ValueError("invalid binomial parameters")
    if k == 0 or p == 1:
        return 1.0
    if p == 0:
        return 0.0
    a, b = math.log(p), math.log1p(-p)
    c = _log_binom(n)
    return min(
        1.0, math.fsum(math.exp(c[i] + i * a + (n - i) * b) for i in range(k, n + 1))
    )


@lru_cache(maxsize=256)
def lower(k, n, alpha):
    if (
        type(k) is not int
        or type(n) is not int
        or n <= 0
        or not 0 <= k <= n
        or not 0 < alpha < 1
    ):
        raise ValueError("invalid confidence calculation")
    if k == 0:
        return 0.0
    if k == n:
        return math.exp(math.log(alpha) / n)
    lo, hi = 0.0, k / n
    for _ in range(45):
        m = (lo + hi) / 2
        if upper_tail(k, n, m) < alpha:
            lo = m
        else:
            hi = m
    return lo
