"""Plan CLBlast configuration measurements on a new device, without target files.

Input consists of one descriptor, a lookup cap and an optional ordered prefix of
the returned tickets with observations. This module never dispatches a kernel.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import digest, read, save
from atlas.metrics import numeric
from portability.analysis import decide
from portability.archive import CAL, TASKS
from portability.portfolio import CAPS, allowance, diverse
from portability.predict import MODES, Predictor, restrict, weights
from portability.study import PREP, training, verify

STRATEGIES = ("selective", "hardware", "fixed", "probes")


def descriptor(raw):
    if not isinstance(raw, dict) or set(raw) != {"vendor", "cu", "mhz"}:
        raise ValueError("provide vendor, cu and mhz")
    vendor = raw["vendor"]
    if (
        not isinstance(vendor, str)
        or not 0 < len(vendor.strip()) <= 80
        or not vendor.isprintable()
    ):
        raise ValueError("invalid vendor")
    for k in ("cu", "mhz"):
        if type(raw[k]) is not int or not 1 <= raw[k] <= 1000000:
            raise ValueError("positive integer hardware descriptors required")
    return dict(raw, vendor=vendor.strip().title())


def measured(row, expected):
    if not isinstance(row, dict) or row.get("ticket") != expected:
        raise ValueError("changed request, wrong order or unpurchased observation")
    if set(row) == {"ticket", "failed"} and row["failed"] is True:
        return 0.0
    x = row.get("duration")
    if set(row) != {"ticket", "duration"} or not numeric(x) or not 1e-100 <= x <= 1e100:
        raise ValueError("positive finite duration or explicit failure required")
    return x


class Planner:
    """Cache the two frozen source fits. Live calls take a request by value."""

    def __init__(self):
        self.lock = verify()
        panel, src = training()
        self.catalogs = panel["catalogs"]
        self.fits = {m: Predictor(panel, restrict(src, m), m) for m in MODES}
        self.folds = read(PREP)["selection"]

    def estimate(self, mode, w):
        compared = self.folds[mode]["folds"]
        values = np.array(
            [
                [compared[s["id"]][k] for k in ("delta_log_speed", "delta_admissions")]
                for s in self.fits[mode].sources
            ]
        )
        gain, number = np.round(w @ values, 10)
        return {
            "expected_log_delta": float(gain),
            "expected_n_delta": float(number),
            "decision": "probes" if gain > 0 and number >= 0 else "hardware",
        }

    def ticket(self, key, role, op, j):
        cat = self.catalogs[op]
        return {
            "ticket": digest([key, role, op, j]),
            "role": role,
            "op": op,
            "index": j,
            "kernel": cat["kernel"],
            "args": dict(cat["args"]),
            "parameters": dict(
                zip(cat["fields"], map(int, cat["keys"][j].split(",")), strict=True)
            ),
        }

    def __call__(self, request):
        required = {"device", "regime", "budget", "strategy"}
        if not isinstance(request, dict) or not required <= set(request) <= required | {
            "observations"
        }:
            raise ValueError(
                "provide device, regime, budget and strategy, optionally observations"
            )
        mode = request["regime"]
        b = request["budget"]
        strategy = request["strategy"]
        obs = request.get("observations", [])
        if (
            type(b) is not int
            or b not in CAPS
            or mode not in MODES
            or strategy not in STRATEGIES
        ):
            raise ValueError("invalid regime, budget or strategy")
        if not isinstance(obs, list) or len(obs) > b:
            raise ValueError("observations must be an ordered prefix within budget")
        device = descriptor(request["device"])
        model = self.fits[mode]
        key = digest(["portable-plan-v1", self.lock, device, mode, b, strategy])
        w = weights(model.sources, device)
        cv = self.estimate(mode, w)
        route = cv["decision"] if strategy == "selective" else strategy
        probes = []
        if route in ("probes", "fixed"):
            probes = [
                self.ticket(key, "probe", f, j)
                for f in CAL
                for j in model.plans[route][f]
            ]
        view = {f: [None] * len(model.geom[f]) for f in CAL}
        seen = []
        for i, task in enumerate(probes[: len(obs)]):
            t = measured(obs[i], task["ticket"])
            seen.append(t)
            view[task["op"]][task["index"]] = t

        def response(queue, phase, estimator=None, estimates=None):
            return {
                "request_hash": key,
                "training_lock": self.lock,
                "decision_at_24": cv,
                "route": route,
                "estimator": estimator,
                "phase": phase,
                "budget": b,
                "paid": len(seen),
                "failed": seen.count(0),
                "remaining": b - len(seen),
                "next": queue,
                "results": estimates,
                "gpu_action": "keep",
                "gpu_hours": None,
                "generated_coverage": None,
                "scope": "FP32 CLBlast configuration proposals only",
            }

        if len(seen) < len(probes):
            return response(probes[len(seen) :], "calibrate")
        # A failed calibration consumes all six slots and loses the update.
        estimator = "hardware" if 0 in seen else route
        pred = model.predict(
            device, view if estimator != "hardware" else None, estimator
        )
        prior = model.predict(device, None, "source")
        # Bind the local queue to the observed calibration, even when ranks tie.
        local = digest([key, obs[: len(probes)]])
        references = {}
        trials = {}
        times = {}
        for f in TASKS:
            r = int(np.argmax(prior[f]))
            references[f] = r
            order, _ = diverse(np.asarray(pred[f]), model.y[f], w, r)
            trials[f] = order[: allowance(route, b)]
            times[f] = [0.0] * len(prior[f])
        jobs = [self.ticket(local, "reference", f, j) for f, j in references.items()]
        for pos in range(allowance(route, b)):
            jobs.extend(self.ticket(local, "trial", f, trials[f][pos]) for f in TASKS)
        if len(probes) + len(jobs) != b:
            raise ValueError("unbalanced budget")
        n = len(obs) - len(probes)
        for row, task in zip(obs[len(probes) :], jobs[:n], strict=True):
            t = measured(row, task["ticket"])
            seen.append(t)
            times[task["op"]][task["index"]] = t
        if n < len(jobs):
            return response(jobs[n:], "compare", estimator)

        results = {}
        for f in TASKS:
            ref = references[f]
            best, ratio, qualified = decide(times[f], ref, trials[f])
            if not math.isfinite(ratio):
                raise ValueError("nonfinite ratio")
            results[f] = {
                "reference": ref,
                "reference_valid": times[f][ref] > 0,
                "index": best,
                "screen_ratio": ratio,
                "next": "independent_verification" if qualified else "keep",
            }
        return response([], "complete", estimator, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out and args.out.resolve() == args.request.resolve():
        p.error("preserve the input observations in a separate file")
    try:
        result = Planner()(read(args.request))
    except (ValueError, OverflowError) as e:
        p.error(str(e))
    if args.out:
        save(args.out, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
