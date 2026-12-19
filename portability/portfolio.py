"""Order trial portfolios before revealing any result on the scored operators."""

from __future__ import annotations

import math

import numpy as np

from .archive import TASKS, digest
from .predict import METHODS, MODES, Predictor, distance, restrict, weights

# Costs include one common incumbent reading per operator. The 6-query
# calibration thus costs exactly one local proposal per scored operator.
CAPS = (12, 24, 48)
RULES = (
    "scratch",
    "grid",
    "rank",
    "source",
    "hardware",
    "fixed",
    "probes",
    "stopping",
    "selective",
)
MARGIN = math.log(1.03)
THRESHOLD = 0.01


def calibrations(rule):
    if rule == "selective":
        raise ValueError("resolve the device choice before pricing")
    if rule not in RULES:
        raise ValueError("unknown rule")
    return 6 if rule in ("probes", "fixed", "stopping") else 0


def allowance(rule, budget):
    if budget not in CAPS:
        raise ValueError("unknown lookup budget")
    return (budget - calibrations(rule)) // len(TASKS) - 1


def trials(plan, rule, budget):
    if rule == "selective":
        rule = plan["choice"]
    cap = allowance(rule, budget)
    if rule == "stopping":
        cap = min(cap, plan["stop"])
    return plan["order"][rule][:cap]


def diverse(mean, source, w, reference):
    """Greedy expected improvement over the best option covered per source.

    Translate the complete joint source vectors so their weighted mean matches
    the forecast, preserving covariance between settings on the same device.
    """
    centered = source - (w @ source)[None, :] + mean[None, :]
    baseline = centered[:, reference]
    top = baseline.copy()
    order = []
    gains = []
    for _ in range(7):
        e = np.maximum(centered - top[:, None], 0)
        gain = w @ e
        gain[[reference, *order]] = -np.inf
        # Deterministic ties prefer larger predictions and then catalog order.
        best = np.flatnonzero(np.round(gain, 10) == np.round(gain.max(), 10))
        j = int(best[np.argmax(mean[best])])
        gains.append(round(float(gain[j]), 10))
        order.append(j)
        top = np.maximum(top, centered[:, j])
    return order, gains


def grid(x, reference):
    # Deterministic space filling, independent of source timings.
    points = distance(x, x)
    selected = [reference]
    for _ in range(7):
        nearest = np.min(points[selected], axis=0)
        nearest[selected] = -1
        selected.append(int(np.argmax(nearest)))
    return selected[1:]


def build(panel, source, forecasts, choices):
    out = {}
    for mode in MODES:
        p = Predictor(panel, restrict(source, mode), mode)
        policies = {}
        for d in p.targets:
            identifier = d["id"]
            forecasts_i = forecasts[mode][identifier]
            if set(forecasts_i) != set(METHODS):
                raise ValueError("incomplete prediction")
            w = weights(p.sources, d)
            decisions = {}
            for f in TASKS:
                y = p.y[f]
                n = y.shape[1]
                # Strong source-informed incumbent. In the withheld regime
                # this sees only the projection from the two anchor operators.
                ref = int(np.argmax(forecasts_i["source"][f]))
                indices = [j for j in range(n) if j != ref]
                order = {
                    "scratch": sorted(
                        indices, key=lambda j: digest(["uniform", identifier, f, j])
                    )[:7],
                    "grid": grid(p.geom[f], ref),
                    "rank": sorted(
                        indices, key=lambda j: -forecasts_i["hardware"][f][j]
                    )[:7],
                }
                for method in ("source", "hardware", "fixed", "probes"):
                    wt = w if method != "source" else np.full_like(w, 1 / len(w))
                    order[method], utility = diverse(
                        np.array(forecasts_i[method][f]), y, wt, ref
                    )
                order["stopping"] = order["probes"]
                if any(
                    len(set(v)) != 7 or ref in v or not set(v) <= set(indices)
                    for v in order.values()
                ):
                    raise ValueError("duplicate or invalid trials")
                stop = next((j for j, g in enumerate(utility) if g < THRESHOLD), 7)
                decisions[f] = {
                    "reference": ref,
                    "order": order,
                    "stop": stop,
                    "probe_utility": utility,
                    "choice": choices[mode]["targets"][identifier]["decision"],
                }
            policies[identifier] = decisions
        out[mode] = policies
    return out
