"""Transfer scores across devices using six measurements on two other operators.

The inference interface has no access to the scored target tables. Operands
are arrays indexed by the panel's hashed, shared configuration order.
"""

from __future__ import annotations

import math

import numpy as np

from .archive import ALL, CAL, TASKS, digest

MODES = ("familiar", "withheld")
METHODS = ("source", "hardware", "fixed", "probes", "shuffled")
RIDGE = 0.04


def features(f, parameters):
    """Log workgroup size, outputs per thread and load-vector proxy."""
    p = parameters
    if f == "copy":
        a, b, c = (
            p["COPY_DIMX"] * p["COPY_DIMY"],
            p["COPY_WPT"] * p["COPY_VW"],
            p["COPY_VW"],
        )
    elif f == "xaxpy":
        a, b, c = p["WGS"], p["WPT"] * p["VW"], p["VW"]
    elif f == "transpose":
        a, b, c = p["TRA_DIM"] ** 2, p["TRA_WPT"] ** 2, 1
    elif f == "pad":
        a, b, c = p["PAD_DIMX"] * p["PAD_DIMY"], p["PAD_WPTX"] * p["PAD_WPTY"], 1
    elif f == "xger":
        a, b, c = p["WGS1"] * p["WGS2"], p["WPT"] ** 2, 1
    elif f == "xgemv_fast":
        a, b, c = p["WGS2"], p["WPT2"], p["VW2"]
    elif f == "xgemm":
        a = p["MDIMC"] * p["NDIMC"]
        b, c = p["MWG"] * p["NWG"] / a, math.sqrt(p["VWM"] * p["VWN"])
    elif f == "xgemm_direct":
        a = p["MDIMCD"] * p["NDIMCD"]
        b, c = p["WGD"] ** 2 / a, math.sqrt(p["VWMD"] * p["VWND"])
    else:
        raise ValueError("unknown configuration schema")
    return [math.log2(a / 128), math.log2(b / 4), math.log2(c)]


def geometry(panel):
    return {
        f: np.array(
            [
                features(
                    f, dict(zip(row["fields"], map(int, k.split(",")), strict=True))
                )
                for k in row["keys"]
            ]
        )
        for f, row in panel["catalogs"].items()
    }


def distance(x, centers):
    return ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def neutral(x):
    return int(np.argmin(np.sum(x * x, axis=1)))


def weights(sources, target):
    """Trust descriptors where available. 1 MHz is a missing clock sentinel."""

    def sq(a, b):
        return math.log2(a / b) ** 2 if min(a, b) > 1 else 0.0

    costs = [
        math.log2(s["cu"] / target["cu"]) ** 2 / 4
        + sq(s["mhz"], target["mhz"])
        + 2 * (s["vendor"] != target["vendor"])
        for s in sources
    ]
    vals = np.exp(-0.5 * (np.array(costs) - min(costs)))
    return vals / vals.sum()


def log_gain(times, ref):
    x = np.asarray(times, dtype=float)
    if not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("nonpositive or absent table entry")
    return np.log(x[..., ref, None]) - np.log(x)


def designs(cal, base):
    """Select high conditional-variance contrasts without any scoring labels."""
    plans = {"fixed": {}, "probes": {}}
    for f in CAL:
        z = cal[f]
        r = base[f]
        plans["fixed"][f] = [r, *[i for i in range(z.shape[1]) if i != r][:2]]
        x = z - z.mean(axis=0)
        cov = x.T @ x / len(z)
        selected = [r]
        for _ in range(2):
            gain = np.diag(cov).copy()
            gain[selected] = -np.inf
            j = int(np.argmax(gain))
            selected.append(j)
            cov = cov - np.outer(cov[:, j], cov[j, :]) / (cov[j, j] + RIDGE)
        plans["probes"][f] = selected
    return plans


def shift(cal, f, plan):
    r, a, b = plan[f]
    x = cal[f]
    offset = x[..., r, None]
    return x[..., [a, b]] - offset


def contrast(cal, plan):
    return np.concatenate([shift(cal, f, plan) for f in CAL], axis=-1)


class Predictor:
    """Fit one information regime. No scored labels enter the withheld regime."""

    def __init__(self, panel, source, mode):
        if mode not in MODES:
            raise ValueError("information regime")
        self.mode = mode
        self.panel = panel
        self.sources = [d for d in panel["devices"] if d["group"] == "source"]
        self.targets = [d for d in panel["devices"] if d["group"] != "source"]
        if set(source) != {d["id"] for d in self.sources}:
            raise ValueError("source/target leakage or missing source")
        self.geom = geometry(panel)
        self.base = {f: neutral(x) for f, x in self.geom.items()}

        def table(f):
            t = np.array([source[d["id"]][f] for d in self.sources])
            if t.shape != (len(self.sources), len(self.geom[f])):
                raise ValueError("bad source table")
            return log_gain(t, self.base[f])

        self.cal = {f: table(f) for f in CAL}
        self.plans = designs(self.cal, self.base)
        if mode == "familiar":
            self.y = {f: table(f) for f in TASKS}
        else:
            # A novel operator receives a kernel smoother over both anchor
            # families, using only launch geometry as the common coordinates.
            g = np.concatenate([self.geom[f] for f in CAL])
            z = np.concatenate([self.cal[f] for f in CAL], axis=1)
            self.y = {}
            for f in TASKS:
                v = np.exp(-0.5 * distance(self.geom[f], g))
                v /= v.sum(axis=1, keepdims=True)
                y = z @ v.T
                self.y[f] = y - y[:, self.base[f], None]
        self.slices = {}
        start = 0
        for f in TASKS:
            n = self.y[f].shape[1]
            self.slices[f] = slice(start, start + n)
            start += n
        self.Y = np.concatenate([self.y[f] for f in TASKS], axis=1)
        self.X = {m: contrast(self.cal, plan) for m, plan in self.plans.items()}

    def calibration(self, row, method):
        if set(row) != set(CAL):
            raise ValueError("only the disjoint calibration operators may be observed")
        z = []
        for f in CAL:
            expected = set(self.plans[method][f])
            if (
                len(row[f]) != len(self.geom[f])
                or {j for j, t in enumerate(row[f]) if t is not None} != expected
            ):
                raise ValueError("missing purchase or unregistered target measurement")
            a, b, c = self.plans[method][f]
            z.extend(log_gain([row[f][k] for k in (a, b, c)], 0)[1:])
        return np.array(z)

    def predict(self, target, view, method):
        if method not in METHODS:
            raise ValueError("unknown estimator")
        w = weights(self.sources, target)
        if method == "source":
            w = np.full(len(w), 1.0 / len(w))
        mean = w @ self.Y
        if method in ("hardware", "source"):
            if view is not None:
                raise ValueError("unpaid calibration")
        else:
            plan = "probes" if method == "shuffled" else method
            x = self.X[plan]
            z = self.calibration(view, plan)
            dx = x - w @ x
            correction = np.linalg.solve(
                dx.T @ (w[:, None] * dx) + np.eye(4) * RIDGE, z - w @ x
            )
            mean += ((dx @ correction) * w) @ self.Y
        if not np.isfinite(mean).all():
            raise ValueError("nonfinite forecast")
        # Prevent platform-dependent floating ties within indistinguishable
        # geometries from changing which program is offered.
        return {f: np.round(mean[s], 10).tolist() for f, s in self.slices.items()}


def restrict(source, mode):
    if mode not in MODES:
        raise ValueError("unknown exposure")
    return {
        i: {f: row[f] for f in (ALL if mode == "familiar" else CAL)}
        for i, row in source.items()
    }


def shuffle_map(devices):
    # Deterministic within-stratum cyclic negative control. Keep the singleton
    # fixed, as there is no same-group permutation for it.
    ids = {}
    for g in sorted({d["group"] for d in devices}):
        group = sorted(
            [d["id"] for d in devices if d["group"] == g],
            key=lambda i: digest(["control", i]),
        )
        for n, i in enumerate(group):
            ids[i] = group[(n + 1) % len(group)]
    return ids


def failed_calibrations(views, plans):
    return {
        i: {
            p: sum(row[f][j] == 0 for f in CAL for j in plan[f])
            for p, plan in plans.items()
        }
        for i, row in views.items()
    }


def forecasts(panel, source, views):
    out = {}
    for mode in MODES:
        predictor = Predictor(panel, restrict(source, mode), mode)
        shuffled = shuffle_map(predictor.targets)
        if set(views) != set(shuffled):
            raise ValueError("missing device or leakage")
        block = {}
        for d in predictor.targets:
            i = d["id"]
            block[i] = {}
            for method in METHODS:
                view = None
                if method not in ("source", "hardware"):
                    raw = views[shuffled[i] if method == "shuffled" else i]
                    design = predictor.plans[
                        "probes" if method == "shuffled" else method
                    ]
                    view = {
                        f: [v if j in design[f] else None for j, v in enumerate(raw[f])]
                        for f in CAL
                    }
                if view is not None and any(t == 0 for f in CAL for t in view[f]):
                    # All slots cost a lookup. A partial design cannot
                    # update the posterior, so retain the hardware prior.
                    block[i][method] = predictor.predict(d, None, "hardware")
                else:
                    block[i][method] = predictor.predict(d, view, method)
        out[mode] = block
    return out
