"""Sensitivity of the measured graph to runs of neighboring CPU timing rounds."""

from __future__ import annotations

import argparse
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.checks import equivalent
from atlas.core import ROOT, read, save
from atlas.metrics import quantile
from scripts.application import summarize

DRAWS = 2000
BLOCKS = (1, 5, 10)


def estimate(rounds):
    medians = {k: st.median(r[k] for r in rounds) for k in sorted(rounds[0])}
    baseline = min((k for k in medians if k != "generated"), key=medians.__getitem__)
    a, b = medians[baseline], medians["generated"]
    return dict(incumbent=baseline, before_us=a, after_us=b, ratio=a / b, saving_us=a - b)


def draw(build, length, rng):
    # Keep each round's implementations together. Never cross a build boundary.
    n = len(build)
    if not 0 < length <= n:
        raise ValueError("invalid block")
    result = []
    while len(result) < n:
        i = rng.randrange(n)
        result.extend(build[(i + j) % n] for j in range(length))
    return result[:n]


def summarize_rounds(records):
    original = summarize(records)
    builds = [[dict(r) for r in b["data"]["rounds"]] for b in records["builds"][1:]]
    observed = estimate([r for block in builds for r in block])
    pooled = original["pooled"]
    equivalent(
        (observed["before_us"], observed["after_us"]),
        (pooled["incumbent_us"], pooled["generated_us"]),
    )
    output = []
    for size in BLOCKS:
        rng = random.Random(27833 + size)
        sample = [
            estimate([r for build in builds for r in draw(build, size, rng)]) for _ in range(DRAWS)
        ]
        ci = {
            k: [quantile([m[k] for m in sample], p) for p in (0.025, 0.975)]
            for k in ("saving_us", "ratio")
        }
        winners = {
            k: sum(m["incumbent"] == k for m in sample) for k in builds[0][0] if k != "generated"
        }
        output.append(
            dict(
                block=size,
                intervals=ci,
                reference_counts=winners,
                positive_draws=sum(m["saving_us"] > 0 for m in sample),
            )
        )
    return dict(
        observed=observed,
        replicate_sizes=list(map(len, builds)),
        draws=DRAWS,
        scope="post-selection circular block resampling of measured host rounds within each build",
        sensitivity=output,
        payback_calls=original["cpu_payback"]["calls"],
        gpu_action="keep",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "traces/application/raw.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = summarize_rounds(read(args.raw))
    save(args.out, data)
    print(data["sensitivity"][1])
