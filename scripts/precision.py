"""Exact box sensitivity of the fixed linear log-time update, after scoring.

For a given device six timing perturbations are shared across all its settings.
The worst average absolute error of the unrounded predictor occurs at one of
64 joint corners. Never let different settings choose different perturbations.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import save
from portability.analysis import csvfile
from portability.archive import CAL, TASKS, get
from portability.predict import MODES, RIDGE, Predictor, log_gain, restrict, weights
from portability.study import CALIBRATION, OFFERS, TEST, training, verify
from unseen.panel import FAMILIES
from unseen.study import TARGET, assemble, check

R = np.kron(np.eye(2), np.array([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0]]))
SIGNS = np.asarray(list(itertools.product((-1.0, 1.0), repeat=6)))
TOL = 2e-10
FACTORS = (1.0, 1.01, 1.03, 1.05, 1.1, 1.25, 1.5, 2.0)


class Sensitivity:
    def __init__(self, offset, linear, mass):
        self.offset = np.asarray(offset, dtype=float)
        self.linear = np.asarray(linear, dtype=float)
        self.mass = np.asarray(mass, dtype=float)
        d, q = self.offset.shape
        if (
            not d
            or self.linear.shape != (d, 6, q)
            or self.mass.shape != (q,)
            or not math.isclose(float(self.mass.sum()), 1.0)
            or np.any(self.mass < 0)
            or not all(
                np.isfinite(u).all() for u in (self.offset, self.linear, self.mass)
            )
        ):
            raise ValueError("invalid error surface")
        self.slopes = SIGNS @ self.linear

    def evaluate(self, factor):
        if factor < 1.0 or not math.isfinite(factor):
            raise ValueError("invalid measurement factor")
        # Absolute loss is convex. A box is the convex hull of its vertices.
        values = self.slopes * math.log(factor)
        values += self.offset[:, None, :]
        np.abs(values, out=values)
        return values @ self.mass

    def mean_max(self, factor):
        return float(self.evaluate(factor).max(axis=1).mean())

    def bracket(self, baseline):
        if self.mean_max(1.0) + TOL >= baseline:
            return {"status": "no strict initial advantage"}
        # Integer parts per million prevent platform-dependent loop termination.
        lo = 0
        hi = 1000000

        def loss(ppm):
            return self.mean_max(1 + ppm / 1e6)

        while loss(hi) - TOL < baseline:
            lo = hi
            if hi >= 31000000:
                return {"status": "no crossing through factor 32"}
            hi = min(31000000, 2 * hi)
        while hi - lo > 1:
            mid = (hi + lo) // 2
            if loss(mid) < baseline:
                lo = mid
            else:
                hi = mid
        while lo > 0 and loss(lo) + TOL >= baseline:
            lo -= 1
        while loss(hi) - TOL < baseline:
            hi += 1
        return {
            "status": "bracketed",
            "safe_ppm": lo,
            "adverse_ppm": hi,
            "safe_loss": loss(lo),
            "adverse_loss": loss(hi),
        }


def calculate(name, ops, model, devices, calibration, truth, locked):
    x = (model.X if isinstance(model, Predictor) else model.design)["probes"]
    z = np.concatenate([model.y[f] for f in ops], axis=1)
    mass = []
    for f in ops:
        count = model.y[f].shape[1]
        mass.extend(
            0.0 if j == model.base[f] else 1 / (len(ops) * (count - 1))
            for j in range(count)
        )
    wgt = np.asarray(mass)
    offsets = []
    effects = []
    baseline = {"hardware": [], "source": []}
    inputs = []
    for d in devices:
        i = d["id"]
        w = weights(model.sources, d)
        data = calibration[i]
        plan = model.plans["probes"]
        obs = [data[f][j] for f in CAL for j in plan[f]]
        if not np.isfinite(obs).all() or min(obs) <= 0:
            raise ValueError("incomplete anchor")
        inputs.append(obs)
        dx = x - w @ x
        beta = np.linalg.solve(
            dx.T @ (w[:, None] * dx) + RIDGE * np.eye(4), dx.T @ (w[:, None] * z)
        )
        linear = R.T @ beta
        unrounded = w @ z + (R @ np.log(obs) - w @ x) @ beta
        pred = np.concatenate([locked[i]["probes"][f] for f in ops])
        if not np.allclose(unrounded, pred, atol=5.1e-11, rtol=0):
            raise ValueError("does not recover released forecast")
        actual = np.concatenate([log_gain(truth[i][f], model.base[f]) for f in ops])
        for k, losses in baseline.items():
            p = np.concatenate([locked[i][k][f] for f in ops])
            losses.append(float(np.abs(p - actual) @ wgt))
        offsets.append(unrounded - actual)
        effects.append(linear)
    s = Sensitivity(offsets, effects, wgt)
    if not np.allclose(
        s.linear.reshape(len(devices), 2, 3, -1).sum(axis=2), 0, rtol=0, atol=5e-14
    ):
        raise ValueError("common drift should cancel separately within each operator")
    means = {k: float(np.mean(v)) for k, v in baseline.items()}
    bound = s.bracket(min(means.values()))
    test = (1 + bound["adverse_ppm"] / 1e6) if bound["status"] == "bracketed" else 1.05
    maximum = s.evaluate(test)
    witnesses = []
    for d, idx, initial, targets, losses in zip(
        devices, range(len(devices)), inputs, s.offset, maximum, strict=True
    ):
        i = d["id"]
        corner = int(np.argmax(losses))
        signs = SIGNS[corner]
        values = np.asarray(initial) * np.exp(signs * math.log(test))
        indices = model.plans["probes"]
        maps = {
            f: dict(zip(indices[f], values[3 * j : 3 * j + 3], strict=True))
            for j, f in enumerate(CAL)
        }
        if isinstance(model, Predictor):
            selected = {
                f: [maps[f].get(j) for j in range(len(calibration[i][f]))] for f in CAL
            }
            a = model.predict(d, selected, "probes")
        else:
            a = model.update(d, "probes", maps)
        p = np.concatenate([a[f] for f in ops])
        actual = np.concatenate([log_gain(truth[i][f], model.base[f]) for f in ops])
        replay = float(np.abs(p - actual) @ wgt)
        if abs(replay - losses[corner]) > TOL or not np.allclose(
            p - actual,
            targets + math.log(test) * (signs @ s.linear[idx]),
            rtol=0,
            atol=TOL,
        ):
            raise ValueError("corner failed original estimator replay")
        witnesses.append(
            {
                "regime": name,
                "device": i,
                "factor": test,
                "multiply_if_1_else_divide": "".join(
                    "1" if x > 0 else "0" for x in signs
                ),
                "continuous_mae": float(losses[corner]),
                "replayed_mae": replay,
            }
        )
    worst = {str(k): s.mean_max(k) for k in FACTORS}
    if any(b + TOL < a for a, b in itertools.pairwise(worst.values())):
        raise ValueError("nonmonotone uncertainty set")
    if bound["status"] == "bracketed" and np.mean(
        [r["replayed_mae"] for r in witnesses]
    ) < min(means.values()):
        raise ValueError("missing witness")
    result = {
        "profiles": len(devices),
        "settings": z.shape[1],
        "methods": means,
        "strictest": min(means, key=means.get),
        "bracket": bound,
        "worst_unrounded_mae": worst,
        "verified_corners": len(witnesses),
    }
    print(name, means, bound, flush=True)
    return result, witnesses


def run(out):
    root = verify()
    panel, source = training()
    book = get(OFFERS)
    if book["lock"] != root:
        raise ValueError("different procedure")
    cal = get(CALIBRATION)["rows"]
    target = get(TEST)["rows"]
    output = {
        "scope": "post hoc sensitivity of archived MAE to a box of log calibration errors",
        "perturbed": "six timings on each target with source, geometry, labels and control predictions fixed",
        "rounding_tolerance": TOL,
        "results": {},
    }
    records = []
    for mode in MODES:
        model = Predictor(panel, restrict(source, mode), mode)
        row, data = calculate(
            mode, TASKS, model, model.targets, cal, target, book["forecasts"][mode]
        )
        output["results"][mode] = row
        records.extend(data)
    _, issued = check()
    other, meta, views = assemble()
    raw = get(TARGET)["rows"]
    for group, ops in FAMILIES.items():
        row, data = calculate(
            group, ops, other, meta["devices"], views, raw, issued["predictions"]
        )
        output["results"][group] = row
        records.extend(data)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "calibration.json", output)
    csvfile(out / "witnesses.csv", records)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
