"""Reselect the fastest eligible comparator on every operator resample.

All 6**6 ordered resamples are counted with their exact multiplicity. This
sensitivity holds the observed search outcomes and budgets fixed.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import OPS, save
from atlas.simulator import load_tasks
from scripts.explorer import pack
from scripts.frontiers import AGENTS
from scripts.report import table


def compositions(size):
    total = math.factorial(size)
    for draw in combinations_with_replacement(range(size), size):
        counts = tuple(draw.count(x) for x in range(size))
        yield counts, total // math.prod(math.factorial(n) for n in counts)


def percentile(samples, q):
    threshold = math.ceil(sum(w for _, w in samples) * q)
    count = 0
    for value, w in sorted(samples):
        count += w
        if count >= threshold:
            return value
    raise ValueError("empty distribution")


def vectors(p):
    rows = p["rows"]
    if [(r[0], r[1]) for r in rows] != [(t.op, t.id) for t in load_tasks("test")]:
        raise ValueError("wrong suite order")
    if any(
        (r[2] == "incumbent" and r[3] != 1) or not math.isfinite(r[3]) or r[3] <= 0
        for r in rows
    ):
        raise ValueError("invalid performance or fallback")
    grouped = [[r for r in rows if r[0] == op] for op in OPS]
    return [
        (math.fsum(math.log(r[3]) for r in g), sum(r[2] != "incumbent" for r in g))
        for g in grouped
    ]


def score(v, counts):
    speed = math.exp(math.fsum(k * t[0] for k, t in zip(counts, v, strict=True)) / 24)
    coverage = sum(k * t[1] for k, t in zip(counts, v, strict=True))
    return speed, coverage


def audit(study, *, broader=False):
    points = study["points"]
    primary = next(x for x in points if x["id"] == study["primary"])
    controls = [
        x
        for x in points
        if x["cap"] == 16
        and (
            x["policy"] in AGENTS
            or (broader and x["policy"] in ("gp", "autotune", "scratch", "kt_mls"))
        )
    ]
    candidates = [primary, *controls]
    v = [vectors(p) for p in candidates]
    uniform = (1,) * 6
    for data, point in zip(v, candidates, strict=True):
        s, a = score(data, uniform)
        if not math.isclose(s, point["speed"], rel_tol=1e-14) or a != point["accepted"]:
            raise ValueError("operator totals do not reconstruct")
    chosen = Counter()
    speed_samples = []
    gap_samples = []
    passes = cold = 0
    full = None
    for counts, n in compositions(6):
        scores = [score(t, counts) for t in v]
        # Retain issued rounding for the observed composition.
        if counts == uniform:
            scores = [(p["speed"], p["accepted"]) for p in candidates]
        j = max(
            range(1, len(candidates)),
            key=lambda j: (*scores[j], -candidates[j]["worker"]),
        )
        other = candidates[j]
        speed = scores[0][0] / scores[j][0]
        gap = scores[0][1] - scores[j][1]
        ok = (
            scores[0][0] >= scores[j][0]
            and gap >= 0
            and 2 * primary["tokens"] <= other["tokens"]
        )
        accepted = ok and 2 * primary["worker"] <= other["worker"]
        passes += n * accepted
        cold += n * (
            ok
            and 2 * (primary["worker"] + primary["setup"])
            <= other["worker"] + other["setup"]
        )
        chosen[other["id"]] += n
        speed_samples.append((speed, n))
        gap_samples.append((gap, n))
        if counts == uniform:
            if not broader and other["id"] != study["fastest"]:
                raise ValueError("different named comparison")
            full = {
                "selected": primary["id"],
                "reference": other["id"],
                "speed_ratio": speed,
                "gap": gap,
                "joint": accepted,
                "time_ratio": primary["worker"] / other["worker"],
                "tokens": primary["tokens"],
                "ref_tokens": other["tokens"],
            }
    n = sum(chosen.values())
    if n != 6**6:
        raise ValueError("resampling support incomplete")
    return dict(
        draw=study["label"],
        seed=study["seed"],
        pool="expanded" if broader else "agents",
        **full,
        replicates=n,
        joint_share=passes / n,
        cold_share=cold / n,
        lower=percentile(speed_samples, 0.025),
        upper=percentile(speed_samples, 0.975),
        lower_n=percentile(gap_samples, 0.025),
        upper_n=percentile(gap_samples, 0.975),
        reselections=" ".join(f"{k}:{c}" for k, c in sorted(chosen.items())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    folder = p.parse_args().out
    studies = pack()["studies"]
    records = []
    report = {}
    for broader in (False, True):
        block = [audit(r, broader=broader) for r in studies]
        if len(block) != 23:
            raise ValueError("wrong campaign")
        records.extend(block)
        report[block[0]["pool"]] = {
            "joint": sum(r["joint"] for r in block),
            "lower_speed_and_coverage": sum(
                r["joint"] and r["lower"] >= 1 and r["lower_n"] >= 0 for r in block
            ),
            "primary": block[0],
        }
    folder.mkdir(exist_ok=True, parents=True)
    table(folder / "resampling.csv", records)
    save(folder / "resampling.json", report)
    print(report)
