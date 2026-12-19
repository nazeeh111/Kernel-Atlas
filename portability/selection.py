"""Should six lookups go to calibration or to the scored operators?

Estimate this before making any purchase. Each training device stands in for
a future target once. Its entire source architecture is removed from the fit.
"""

from __future__ import annotations

import math

import numpy as np

from .archive import CAL, TASKS
from .portfolio import MARGIN, diverse
from .predict import MODES, Predictor, restrict, weights


def family(device):
    a = device["arch"]
    if a == "SM8.9":
        return "Ada"
    if a.startswith("SM"):
        return a.split(".")[0]
    if a.startswith("gfx"):
        # Separate Navi 1 (gfx101x) from Navi 2 (gfx103x).
        return a[:6] if a.startswith("gfx10") else a[:5]
    raise ValueError("unknown source group")


def benefits(panel, source, mode):
    data = restrict(source, mode)
    full = Predictor(panel, data, mode)
    devices = full.sources
    rows = {}
    for held in sorted({family(s) for s in devices}):
        training = [s for s in devices if family(s) != held]
        fitted = Predictor(
            dict(panel, devices=training),
            {s["id"]: data[s["id"]] for s in training},
            mode,
        )
        for h, target in enumerate(devices):
            if family(target) != held:
                continue
            i = target["id"]
            view = {
                f: [
                    t if j in fitted.plans["probes"][f] else None
                    for j, t in enumerate(data[i][f])
                ]
                for f in CAL
            }
            s = fitted.predict(target, None, "source")
            b = fitted.predict(target, None, "hardware")
            a = fitted.predict(target, view, "probes")
            w = weights(training, target)
            outcomes = []
            for predictions, slots in [(a, 2), (b, 3)]:
                ratios = []
                for f in TASKS:
                    ref = int(np.argmax(s[f]))
                    order, _ = diverse(np.array(predictions[f]), fitted.y[f], w, ref)
                    # In the withheld branch these are projections derived from
                    # copy and AXPY on h. No scored-family durations are supplied.
                    y = full.y[f][h]
                    best = max(y[j] - y[ref] for j in order[:slots])
                    ratios.append(float(best) if best >= MARGIN else 0.0)
                outcomes.append(
                    [math.fsum(ratios) / len(TASKS), sum(v > 0 for v in ratios)]
                )
            rows[i] = {
                "fold": held,
                "delta_log_speed": outcomes[0][0] - outcomes[1][0],
                "delta_admissions": outcomes[0][1] - outcomes[1][1],
            }
    if set(rows) != set(data):
        raise ValueError("incomplete validation")
    return rows


def choose(panel, source):
    devices = [d for d in panel["devices"] if d["group"] == "source"]
    choices = {}
    for mode in MODES:
        table = benefits(panel, source, mode)
        values = np.array(
            [
                [table[s["id"]][key] for key in ("delta_log_speed", "delta_admissions")]
                for s in devices
            ]
        )
        target = {}
        for d in panel["devices"]:
            if d["group"] == "source":
                continue
            delta, n = np.round(weights(devices, d) @ values, 10)
            target[d["id"]] = {
                "expected_log_delta": float(delta),
                "expected_n_delta": float(n),
                "decision": "probes" if delta > 0 and n >= 0 else "hardware",
            }
        choices[mode] = {"folds": table, "targets": target}
    return choices
