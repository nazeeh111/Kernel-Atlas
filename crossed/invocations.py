"""Payment arithmetic on the recorded numbers, without an intermediate float product."""

from __future__ import annotations

from fractions import Fraction

from atlas.metrics import numeric


def first(upfront_s, saving_us):
    if not numeric(upfront_s) or upfront_s < 0 or not numeric(saving_us):
        raise ValueError("invalid price or saving")
    if saving_us <= 0:
        return None
    a, b = upfront_s.as_integer_ratio()
    c, d = saving_us.as_integer_ratio()
    return -(-(a * d * 1_000_000) // (b * c))


def net(upfront_s, saving_us, calls):
    if type(calls) is not int or calls < 0:
        raise ValueError("nonnegative integer call count required")
    try:
        return float(calls * Fraction(saving_us) / 1_000_000 - Fraction(upfront_s))
    except OverflowError as exc:
        raise ValueError("unrepresentable invocation count") from exc
