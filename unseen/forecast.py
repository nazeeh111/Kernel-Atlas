"""Forecast unopened operators with the original two-anchor transfer model."""

from __future__ import annotations

import math

import numpy as np

from portability.archive import CAL
from portability.predict import (
    METHODS,
    RIDGE,
    contrast,
    designs,
    distance,
    geometry,
    log_gain,
    neutral,
    shuffle_map,
    weights,
)

from .panel import KERNELS

SEARCH = ("scratch", "grid", "source", "hardware", "fixed", "probes")


def feature(f, p):
    if f == "Xdot":
        a, b, c = p["WGS1"], 1, 1
    elif f == "XdotEpilogue":
        a, b, c = p["WGS2"], 1, 1
    elif f == "TransposePadMatrix":
        a, b, c = p["PADTRA_TILE"] ** 2, p["PADTRA_WPT"] ** 2, 1
    elif f == "Xgemv":
        a, b, c = p["WGS1"], p["WPT1"], 1
    elif f == "XgemvFastRot":
        a, b, c = p["WGS3"], p["WPT3"], p["VW3"]
    else:
        raise ValueError("unregistered operator")
    return [math.log2(a / 128), math.log2(b / 4), math.log2(c)]


def coordinates(cats):
    if set(cats) != set(KERNELS):
        raise ValueError("operator split")
    return {
        f: np.array(
            [
                feature(
                    f, dict(zip(row["fields"], map(int, k.split(",")), strict=True))
                )
                for k in row["keys"]
            ]
        )
        for f, row in cats.items()
    }


def greedy(y, mu, w, reference):
    z = y - (w @ y)[None, :] + mu[None, :]
    best = z[:, reference]
    idx = []
    values = []
    for _ in range(3):
        gain = w @ np.maximum(z - best[:, None], 0.0)
        gain[[reference, *idx]] = -np.inf
        tied = np.flatnonzero(np.round(gain, 10) == np.round(gain.max(), 10))
        j = int(tied[np.argmax(mu[tied])])
        idx.append(j)
        values.append(round(float(gain[j]), 10))
        best = np.maximum(best, z[:, j])
    return idx, values


def grid(x, ref):
    d = distance(x, x)
    indices = [ref]
    for _ in range(3):
        g = d[indices].min(axis=0)
        g[indices] = -1
        indices.append(int(np.argmax(g)))
    return indices[1:]


class Projection:
    """The constructor accepts only the two calibration tables on source devices."""

    def __init__(self, sources, catalogs, times, new_catalogs):
        if set(catalogs) != set(CAL) or set(times) != {d["id"] for d in sources}:
            raise ValueError("unexpected inputs")
        if any(set(t) != set(CAL) for t in times.values()) or any(
            d["group"] != "source" for d in sources
        ):
            raise ValueError("scored table or target in source")
        self.sources = sources
        x = geometry({"catalogs": catalogs})
        base = {f: neutral(x[f]) for f in CAL}
        log = {f: log_gain([times[d["id"]][f] for d in sources], base[f]) for f in CAL}
        self.plans = designs(log, base)
        self.design = {p: contrast(log, q) for p, q in self.plans.items()}
        self.widths = {f: len(x[f]) for f in CAL}
        g = np.concatenate([x[f] for f in CAL])
        z = np.concatenate([log[f] for f in CAL], axis=1)
        self.shape = coordinates(new_catalogs)
        self.base = {f: neutral(self.shape[f]) for f in KERNELS}
        self.y = {}
        for f in KERNELS:
            a = np.exp(-0.5 * distance(self.shape[f], g))
            v = a / a.sum(axis=1, keepdims=True)
            y = z @ v.T
            self.y[f] = y - y[:, self.base[f], None]

    def update(self, device, method, observed=None):
        w = weights(self.sources, device)
        if method not in METHODS:
            raise ValueError("unknown method")
        if method == "source":
            w = np.full_like(w, 1 / len(w))
        corrected = w
        if method in ("hardware", "source"):
            if observed is not None:
                raise ValueError("unpaid observations")
        else:
            plan = "probes" if method == "shuffled" else method
            if observed is None or set(observed) != set(CAL):
                raise ValueError("calibration only")
            values = []
            for f in CAL:
                indices = self.plans[plan][f]
                if set(observed[f]) != set(indices):
                    raise ValueError("unexpected purchases")
                pair = log_gain([observed[f][j] for j in indices], 0)[1:]
                values.extend(pair)
            x = self.design[plan]
            dx = x - w @ x
            solve = np.linalg.solve(
                dx.T @ (w[:, None] * dx) + np.eye(4) * RIDGE, np.asarray(values) - w @ x
            )
            corrected = w + w * (dx @ solve)
        return {f: np.round(corrected @ self.y[f], 10).tolist() for f in KERNELS}


def forecast(model, devices, views):
    swapped = shuffle_map(devices)
    if set(views) != set(swapped):
        raise ValueError("wrong target panel")
    out = {}
    for d in devices:
        i = d["id"]
        out[i] = {}
        for method in METHODS:
            data = None
            if method not in ("hardware", "source"):
                donor = swapped[i] if method == "shuffled" else i
                plan = model.plans["probes" if method == "shuffled" else method]
                data = {f: {j: views[donor][f][j] for j in plan[f]} for f in CAL}
            out[i][method] = model.update(d, method, data)
    return out


def orders(model, devices, forecasts):
    from atlas.core import digest

    output = {}
    for d in devices:
        i = d["id"]
        pred = forecasts[i]
        candidates = {}
        utility = {}
        refs = {f: int(np.argmax(pred["source"][f])) for f in KERNELS}
        w = weights(model.sources, d)
        for method in SEARCH:
            candidates[method] = {}
            utility[method] = {}
            for f in KERNELS:
                ref = refs[f]
                if method == "scratch":
                    eligible = [j for j in range(len(model.y[f][0])) if j != ref]
                    order = sorted(
                        eligible, key=lambda j: digest(["scratch", i, f, j])
                    )[:3]
                elif method == "grid":
                    order = grid(model.shape[f], ref)
                else:
                    a = w if method != "source" else np.full_like(w, 1 / len(w))
                    order, u = greedy(model.y[f], np.asarray(pred[method][f]), a, ref)
                    utility[method][f] = u
                if len(set(order + [ref])) != 4:
                    raise ValueError("repeated trial")
                candidates[method][f] = order
        choices = {}
        for method in SEARCH:
            if method in ("scratch", "grid"):
                extra = min(KERNELS, key=lambda f: digest(["extra", i, f]))
            else:
                extra = max(KERNELS, key=lambda f: utility[method][f][2])
            choices[method] = extra
        output[i] = {
            "reference": refs,
            "order": candidates,
            "extra": choices,
            "utility": utility,
        }
    return output


def plan(entry, method, free=False):
    if method not in SEARCH:
        raise ValueError("unknown search")
    probes = method in ("fixed", "probes") and not free
    return {
        f: entry["order"][method][f][
            : (1 if probes else 2 + int(f == entry["extra"][method]))
        ]
        for f in KERNELS
    }
