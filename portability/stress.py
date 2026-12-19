"""Paired lookup sensitivity, conditional on the locked portfolio orders.

The CLBlast response is fixed for scoring. Only the local decision is
perturbed. Never interpret injected noise as extra hardware repetitions.
"""

from __future__ import annotations

import math

import numpy as np

from atlas.core import ROOT, digest

from .archive import TASKS, get
from .portfolio import MARGIN, trials
from .predict import MODES

INPUTS = tuple(
    ROOT / "traces/panels" / f"{f}_{d}.json.gz"
    for f in ("gemm", "convolution")
    for d in ("A100", "A4000", "A6000", "MI250X")
)
DRAWS = 64
METHODS = ("hardware", "fixed", "probes", "selective", "stopping", "scratch")


def noise_pool():
    values = []
    failed = total = 0
    for p in INPUTS:
        for r in get(p)["rows"]:
            total += 1
            times = np.array(r["times_ms"], dtype=float)
            if r["status"] != "ok" or len(times) != 32 or not np.all(times > 0):
                failed += 1
                continue
            values.extend(np.log(times / np.median(times)))
    if not values or not np.isfinite(values).all():
        raise ValueError("invalid residual calibration")
    return np.array(values), failed, total


def stress(devices, orders, actual):
    pool, failed, total = noise_pool()
    result, raw = {}, {}
    for mode in MODES:
        for scale in (1, 3):
            # The same perturbation field is observed by every method and
            # both information regimes, even when their query orders differ.
            blocks = {m: [] for m in METHODS}
            for d in devices:
                i = d["id"]
                for f in TASKS:
                    t = np.array(actual[i][f])
                    plan = orders[mode][i][f]
                    ref = plan["reference"]
                    rng = np.random.default_rng(int(digest(["timing", i, f])[:16], 16))
                    noise = rng.choice(pool, size=(DRAWS, len(t))) * scale
                    failures = (rng.random(noise.shape) < failed / total) | (
                        t[None, :] <= 0
                    )
                    # The working implementation is already available.
                    failures[:, ref] = False
                    cost = np.where(
                        failures, np.inf, np.log(np.where(t > 0, t, 1))[None, :] + noise
                    )
                    for m in METHODS:
                        slots = [ref, *trials(plan, m, 24)]
                        winner = np.array(slots)[cost[:, slots].argmin(axis=1)]
                        use = cost[:, ref] - cost[np.arange(DRAWS), winner] >= MARGIN
                        if t[ref] <= 0:
                            use[:] = False
                            speed = np.ones(DRAWS)
                        else:
                            speed = t[ref] / t[np.where(use, winner, ref)]
                        blocks[m].append(
                            np.array(
                                [
                                    np.log(speed),
                                    use,
                                    speed < 1 / 1.03,
                                    failures[:, slots].sum(axis=1) + int(t[ref] <= 0),
                                ]
                            )
                        )
            for m in METHODS:
                key = f"{mode}_{scale}_{m}"
                block = np.array(blocks[m])
                speeds = np.exp(block[:, 0].mean(axis=0))
                selected, harms, faults = block[:, 1:].sum(axis=0).astype(int)
                result[key] = {
                    "speed": math.exp(float(np.log(speeds).mean())),
                    "range95": np.quantile(speeds, [0.025, 0.975]).tolist(),
                    "mean_selected": float(selected.mean()),
                    "mean_harmful": float(harms.mean()),
                    "mean_failed": float(faults.mean()),
                }
                raw[key] = {
                    "speed": speeds.tolist(),
                    "selected": selected.tolist(),
                    "harmful": harms.tolist(),
                    "failed": faults.tolist(),
                }
    return {
        "scope": "paired synthetic perturbations of local selection only",
        "draws": DRAWS,
        "calibration": {"residuals": len(pool), "failures": failed, "total": total},
        "aggregate": result,
    }, raw
