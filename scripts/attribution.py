"""Post hoc specificity and opportunity-cost checks on the locked portfolios.

No refitting or target-based strategy selection. Reuse the disclosed estimator
to evaluate counterfactual assignments of already purchased probes.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import save
from portability.analysis import boot_index, contrast, csvfile, decide
from portability.archive import CAL, TASKS, get
from portability.predict import (
    MODES,
    RIDGE,
    Predictor,
    log_gain,
    restrict,
    shuffle_map,
    weights,
)
from portability.study import CALIBRATION, OFFERS, TEST, training, verify

DRAWS = 9999


def compare_orders(times, order):
    def logscore(method, k):
        _, speed, _ = decide(times, order["reference"], order["order"][method][:k])
        return math.log(speed)

    p2 = logscore("probes", 2)
    d2 = logscore("hardware", 2)
    d3 = logscore("hardware", 3)
    p3 = logscore("probes", 3)
    return {
        "two_local_each": p2 - d2,
        "next_direct_trial": d3 - d2,
        "equal_lookups": p2 - d3,
        "three_local_each": p3 - d3,
    }


def recipient(p, device, donors, actual, issued, shuffled):
    """Evaluate every ordered same-group donor, including self, in one fit."""
    z = []
    for view in donors.values():
        selected = {
            f: [v if j in p.plans["probes"][f] else None for j, v in enumerate(view[f])]
            for f in CAL
        }
        z.append(p.calibration(selected, "probes"))
    z = np.array(z)
    w = weights(p.sources, device)
    x = p.X["probes"]
    dx = x - w @ x
    regression = np.linalg.solve(
        dx.T @ (w[:, None] * dx) + np.eye(4) * RIDGE, dx.T @ (w[:, None] * p.Y)
    )
    pred = np.round(w @ p.Y + (z - w @ x) @ regression, 10)
    errors = []
    i = device["id"]
    for f in TASKS:
        y = log_gain(actual[f], p.base[f])
        a = pred[:, p.slices[f]]
        for method, key in [("probes", i), ("shuffled", shuffled[i])]:
            if not np.allclose(
                a[list(donors).index(key)], issued[method][f], rtol=0, atol=1.1e-10
            ):
                raise ValueError("changed forecast under original donor")
        errors.append(np.abs(a - y[None, :]).sum(axis=1) / (len(y) - 1))
    return np.mean(errors, axis=0)


def attribute(panel, src, views, truth, book, mode):
    p = Predictor(panel, restrict(src, mode), mode)
    shuffled = shuffle_map(p.targets)
    strata = sorted({d["group"] for d in p.targets})
    rows = []
    permutation = np.zeros(DRAWS)
    rng = np.random.default_rng(271828)
    for group in strata:
        targets = {d["id"]: d for d in p.targets if d["group"] == group}
        donors = {i: views[i] for i in targets}
        losses = np.array(
            [
                recipient(p, d, donors, truth[i], book["forecasts"][mode][i], shuffled)
                for i, d in targets.items()
            ]
        )
        n = len(donors)
        for a, i in enumerate(targets):
            for b, j in enumerate(donors):
                rows.append(
                    {
                        "regime": mode,
                        "group": group,
                        "recipient": i,
                        "donor": j,
                        "error": losses[a, b],
                    }
                )
        # Uniform permutations, allowing fixed points. Same draw pairing in both regimes.
        idx = np.argsort(rng.random((DRAWS, n)), axis=1)
        permutation += losses[np.arange(n), idx].sum(axis=1)
    permutation /= len(p.targets)
    own = np.mean([r["error"] for r in rows if r["recipient"] == r["donor"]])
    rate = (1 + int(np.sum(permutation <= own))) / (DRAWS + 1)
    sensitivity = {
        "matched": float(own),
        "assignments": len(rows),
        "reassigned": float(permutation.mean()),
        "draws": DRAWS,
        "central95": np.quantile(permutation, [0.025, 0.975]).tolist(),
        "fraction_at_least_as_good": rate,
    }
    paths = []
    for d in p.targets:
        i = d["id"]
        for f in TASKS:
            r = compare_orders(truth[i][f], book["portfolios"][mode][i][f])
            if not math.isclose(
                r["two_local_each"] - r["next_direct_trial"],
                r["equal_lookups"],
                abs_tol=1e-13,
            ):
                raise ValueError("incorrect decomposition")
            paths.append(dict(regime=mode, group=d["group"], device=i, op=f, **r))
    index = boot_index(p.targets)
    effects = {}
    for k in (
        "two_local_each",
        "next_direct_trial",
        "equal_lookups",
        "three_local_each",
    ):
        values = np.array([r[k] for r in paths]).reshape(len(p.targets), len(TASKS))
        d = contrast(values.mean(axis=1), p.targets, index)
        d["speed_ratio"] = math.exp(d["mean"])
        d["ratio_interval"] = list(map(math.exp, d["ci95"]))
        d["by_op"] = {
            f: float(v) for f, v in zip(TASKS, values.mean(axis=0), strict=True)
        }
        # Positive log differences favor the numerator here.
        d.pop("improved")
        d["positive"] = int(sum(values.mean(axis=1) > 0))
        effects[k] = d
    return {"identity": sensitivity, "opportunity": effects}, rows, paths


def run(out):
    root = verify()
    panel, src = training()
    views, actual = get(CALIBRATION)["rows"], get(TEST)["rows"]
    issued = get(OFFERS)
    if issued["lock"] != root or any(
        sum(x.values()) for x in issued["failures"].values()
    ):
        raise ValueError("diagnostic requires complete purchased probes")
    out.mkdir(exist_ok=True, parents=True)
    report = {
        "scope": "exploratory reassignment within fixed archival groups, not causal inference"
    }
    swaps = []
    cost = []
    for mode in MODES:
        data, rows, paths = attribute(panel, src, views, actual, issued, mode)
        report[mode] = data
        swaps.extend(rows)
        cost.extend(paths)
        print(
            mode,
            data["identity"],
            {k: x["speed_ratio"] for k, x in data["opportunity"].items()},
        )
    csvfile(out / "swaps.csv", swaps)
    csvfile(out / "decomposition.csv", cost)
    save(out / "attribution.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
