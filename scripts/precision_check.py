"""Exhaustively replay signed probe perturbations through the original estimators.

This is a slow check of the analytic calculation. No influence matrices or
linear extrapolation are used here. It makes no model or hardware purchases.
"""

from __future__ import annotations

import argparse
import itertools
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import ROOT, read, save
from portability.archive import CAL, TASKS, get
from portability.predict import MODES, Predictor, restrict
from portability.study import CALIBRATION, TEST, training, verify
from unseen.panel import FAMILIES
from unseen.study import TARGET, assemble, check


def replay(model, device, row, fields, truth, factor, original):
    spec = model.plans["probes"]
    data = {op: [None] * len(row[op]) if original else {} for op in CAL}
    pairs = [(op, k) for op in CAL for k in spec[op]]
    if len(pairs) != 6:
        raise ValueError("wrong number of acquisition slots")
    target = {}
    for op in fields:
        v = truth[op]
        target[op] = {
            j: math.log(v[model.base[op]] / x)
            for j, x in enumerate(v)
            if j != model.base[op]
        }
    losses = []
    for choices in itertools.product((1 / factor, factor), repeat=6):
        for (op, k), scale in zip(pairs, choices, strict=True):
            data[op][k] = scale * row[op][k]
        result = (
            model.predict(device, data, "probes")
            if original
            else model.update(device, "probes", data)
        )
        error = st.fmean(
            st.fmean(abs(result[f][j] - y) for j, y in target[f].items())
            for f in fields
        )
        losses.append(error)
    if not math.isclose(losses[0], losses[-1], abs_tol=1e-10, rel_tol=0):
        raise ValueError("common scaling should cancel")
    return max(losses)


def run():
    base = read(ROOT / "results/precision/calibration.json")
    verify()
    check()
    primary, src = training()
    views = get(CALIBRATION)["rows"]
    data = get(TEST)["rows"]
    projection, panel, cal = assemble()
    other = get(TARGET)["rows"]
    n = 0
    rows = []
    for regime in (*MODES, *FAMILIES):
        original = regime in MODES
        if original:
            estimator = Predictor(primary, restrict(src, regime), regime)
            devices = estimator.targets
            fields, anchors, truth = TASKS, views, data
        else:
            estimator = projection
            devices = panel["devices"]
            fields, anchors, truth = FAMILIES[regime], cal, other
        record = base["results"][regime]
        b = record["bracket"]
        points = (
            [
                (1 + b[k + "_ppm"] / 1e6, b[k + "_loss"], k == "safe")
                for k in ("safe", "adverse")
            ]
            if b["status"] == "bracketed"
            else [(1.05, record["worst_unrounded_mae"]["1.05"], False)]
        )
        for factor, expected, advantage in points:
            losses = []
            for d in devices:
                i = d["id"]
                losses.append(
                    replay(estimator, d, anchors[i], fields, truth[i], factor, original)
                )
                n += 64
            value = st.fmean(losses)
            if (
                not math.isclose(value, expected, abs_tol=6e-11, rel_tol=0)
                or (value < min(record["methods"].values())) != advantage
            ):
                raise ValueError("analytical sensitivity not reproduced")
            print(regime, factor, value, flush=True)
            rows.append(
                {
                    "regime": regime,
                    "factor": factor,
                    "direct_replay": value,
                    "below_both_controls": advantage,
                }
            )
    return {
        "corner_evaluations": n,
        "assays": rows,
        "scope": "direct deterministic forecast readback",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = run()
    save(args.out, result)
    print(result["corner_evaluations"], "direct forecasts")
