"""Can confirmation timing change the half-budget decision?

A descriptive bound, separate from the locked Monte Carlo comparison. Only
the terminal launches vary. Prices, compilation and observations from earlier
checkpoints stay on the bill. Allow each duration to move independently in
[0.5, 2] times its nominal value, even for the same program on the same task.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import atomic, digest, read, save
from stability import inputs, summary

NS = 10**9
TRIPLETS = 31 + 31 + 41
# Each worker interval has an additional microsecond on both sides. This is
# outward slack for numerical evaluation, never a quality or cost allowance.
PAD = 1000


def bounds(panel, name):
    """Outward round the input floats as exact rationals, once per side."""
    point = panel["scenario"]["points"][name]
    fixed = Fraction(point["worker"]) - Fraction(point["terminal_launch"])
    if fixed < point["terminal_build"] or not 0 < panel["sigma"] <= 0.03:
        raise ValueError("incompatible bill or timing law")
    nominal = Fraction()
    for task, code in point["offered"].items():
        offer = panel["offers"][task + "/" + code]
        if name not in offer["owners"]:
            raise ValueError("wrong sender")
        durations = offer["nominal_us"]
        if len(durations) != 3 or not all(0 < x < math.inf for x in durations):
            raise ValueError("unbound nominal")
        nominal += sum(map(Fraction, durations)) * TRIPLETS * 1000
    lo = math.floor(fixed * NS + nominal / 2) - PAD
    hi = math.ceil(fixed * NS + nominal * 2) + PAD
    if not 0 < lo <= hi:
        raise ValueError("invalid interval")
    for mode in inputs.ASSOCIATIONS:
        actual = panel["series"][mode][name]["worker"]
        if len(actual) != inputs.REPS or not all(lo <= x * NS <= hi for x in actual):
            raise ValueError("observed worker bill outside the interval")
    return lo, hi


def decision(low, high):
    if high < low:
        raise ValueError("reversed interval")
    if low >= 0:
        return "pass"
    if high < 0:
        return "fail"
    return "uncertain"


def compare(panel):
    case = panel["scenario"]
    by_method = {k: bounds(panel, k) for k in case["points"]}
    a = case["choice"]
    point = case["points"][a]
    low, high = by_method[a]
    charge = Fraction(point["source"]) * NS
    if charge <= 0:
        raise ValueError("missing cold charge")
    for b in case["agents"]:
        ref = case["points"][b]
        if ref["source"] != 0:
            raise ValueError("unexpected archive on reference")
        tokens = ref["tokens"] - 2 * point["tokens"]
        left, right = by_method[b]
        for archive in ("warm", "cold"):
            lo, hi = low, high
            if archive == "cold":
                lo += math.floor(charge)
                hi += math.ceil(charge)
            worst, best = left - 2 * hi, right - 2 * lo
            worker = decision(worst, best)
            yield {
                "profile": case["profile"],
                "seed": case["seed"],
                "cap": case["cap"],
                "choice": a,
                "agent": b,
                "original_fastest": b == case["fixed"],
                "archive": archive,
                "policy_min_ns": lo,
                "policy_max_ns": hi,
                "agent_min_ns": left,
                "agent_max_ns": right,
                "min_reference_minus_twice_policy_ns": worst,
                "max_reference_minus_twice_policy_ns": best,
                "reference_minus_twice_policy_tokens": tokens,
                "worker": worker,
                "both_budgets": worker if tokens >= 0 else "fail",
            }


def consensus(rows, key):
    states = {r[key] for r in rows}
    if len(states) == 1:
        return next(iter(states))
    return "uncertain"


def analyze(path=inputs.TRACES, *, lock=None):
    checks = read(path / "builds/checks.json")
    records = summary.read_records(
        path / "panels", lock or inputs.check(), digest(checks)
    )
    rows = [r for p in records for r in compare(p)]
    report = {}
    for archive in ("warm", "cold"):
        groups = {}
        for row in rows:
            if row["archive"] == archive:
                groups.setdefault((row["profile"], row["seed"]), []).append(row)
        if len(groups) != 23 or sum(map(len, groups.values())) != 81:
            raise ValueError("incomplete comparator set")
        for mode in ("fixed", "any_leader"):
            for metric in ("worker", "both_budgets"):
                results = []
                for candidates in groups.values():
                    fixed = [v for v in candidates if v["original_fastest"]]
                    if len(fixed) != 1:
                        raise ValueError("expected a single original reference")
                    results.append(
                        consensus(fixed if mode == "fixed" else candidates, metric)
                    )
                counts = Counter(results)
                report[f"{archive}_{mode}_{metric}"] = {
                    k: counts[k] for k in ("pass", "fail", "uncertain")
                }
    n = 953 * inputs.REPS * TRIPLETS * 4
    tail = math.erfc(10 / math.sqrt(2))
    if n * tail > 1.3e-14:
        raise ValueError("normal tail bound")
    return {
        "scope": "conditional modeled costs with fixed discoveries and terminal compilation",
        "independent_factors": [0.5, 2.0],
        "outward_padding_ns": PAD,
        "normal_variates": n,
        "union_upper_bound": 1.3e-14,
        "scenarios": report,
        "gpu_action": "keep",
    }, rows


def write(folder, *, lock=None):
    report, rows = analyze(lock=lock)
    folder.mkdir(exist_ok=True, parents=True)
    buff = io.StringIO()
    writer = csv.DictWriter(buff, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(folder / "worker-bounds.csv", buff.getvalue())
    save(folder / "worker-bounds.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(write(parser.parse_args().out))
