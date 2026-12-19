"""Prespecified scores, stratified paired intervals and charged lookup replay."""

from __future__ import annotations

import math
import statistics as st
from collections import defaultdict

import numpy as np

from atlas.core import save
from portability.analysis import boot_index, contrast, csvfile, decide
from portability.predict import METHODS

from .forecast import SEARCH, plan
from .panel import FAMILIES, KERNELS


def predictions(panel, fixed, truth):
    rows = []
    for d in panel["devices"]:
        i = d["id"]
        for f in KERNELS:
            t = truth[i][f]
            r = fixed["neutral"][f]
            ok = all(math.isfinite(x) and x > 0 for x in t)
            for m in METHODS:
                pred = fixed["predictions"][i][m][f]
                if (
                    len(pred) != len(t)
                    or len(t) != len(panel["catalogs"][f]["keys"])
                    or pred[r] != 0
                ):
                    raise ValueError("forecast grid")
                top = int(np.argmax(pred))
                err = (
                    st.fmean(
                        abs(p - math.log(t[r] / v))
                        for j, (v, p) in enumerate(zip(t, pred, strict=True))
                        if j != r
                    )
                    if ok
                    else None
                )
                rows.append(
                    {
                        "id": i,
                        "group": d["group"],
                        "kernel": f,
                        "method": m,
                        "neutral": r,
                        "chosen": top,
                        "settings": len(t),
                        "valid": ok,
                        "mae": err,
                        "top_gain": t[r] / t[top] if ok else None,
                        "harmful": t[top] > 1.03 * t[r] if ok else None,
                    }
                )
    return rows


def forecast_summary(devices, rows):
    lost = {r["id"] for r in rows if not r["valid"]}
    keep = [d for d in devices if d["id"] not in lost]
    out = {"missing": sorted(lost), "overall_pass": not bool(lost), "families": {}}
    if len(keep) < 2 or len({d["group"] for d in keep}) < 2:
        return dict(out, overall_pass=False)
    out["per_implementation"] = {}
    for f in KERNELS:
        vals = {}
        for m in METHODS:
            cells = [
                r["mae"]
                for r in rows
                if r["kernel"] == f and r["method"] == m and r["id"] not in lost
            ]
            if len(cells) != len(keep):
                raise ValueError("incomplete implementation view")
            vals[m] = st.fmean(cells)
        out["per_implementation"][f] = {
            "mae": vals,
            "change_vs_hardware": vals["probes"] - vals["hardware"],
            "change_vs_source": vals["probes"] - vals["source"],
        }
    index = boot_index(keep)
    for name, fields in FAMILIES.items():
        errors = defaultdict(list)
        harms = defaultdict(int)
        for row in rows:
            if row["id"] in lost or row["kernel"] not in fields:
                continue
            m = row["method"]
            errors[m, row["id"]].append(row["mae"])
            harms[m] += row["harmful"]
        if any(len(errors[m, d["id"]]) != len(fields) for m in METHODS for d in keep):
            raise ValueError("missing operator")
        values = {
            m: np.asarray([st.fmean(errors[m, d["id"]]) for d in keep]) for m in METHODS
        }
        stats = {
            m: {"mae": float(values[m].mean()), "harmful": harms[m]} for m in METHODS
        }
        paired = {
            m: contrast(values["probes"] - values[m], keep, index)
            for m in METHODS
            if m != "probes"
        }
        passed = not lost and all(
            paired[m]["upper_adj"] < 0 for m in ("source", "hardware")
        )
        out["overall_pass"] &= passed
        out["families"][name] = {
            "pairs": len(keep) * len(fields),
            "methods": stats,
            "contrasts": paired,
            "pass": passed,
        }
    return out


def portfolio(panel, fixed, truth):
    rows = []
    for d in panel["devices"]:
        i = d["id"]
        entry = fixed["portfolios"][i]
        for rule in (*SEARCH, "probes_extra", "fixed_extra"):
            m = rule.removesuffix("_extra")
            probes = 6 if m in ("probes", "fixed") else 0
            trials = plan(entry, m, rule.endswith("_extra"))
            spent = probes + len(KERNELS) + sum(map(len, trials.values()))
            if spent != (22 if rule.endswith("_extra") else 16):
                raise ValueError("wrong price")
            for f in KERNELS:
                ref = entry["reference"][f]
                ids = trials[f]
                t = truth[i][f]
                winner, speed, admit = decide(t, ref, ids)
                rows.append(
                    {
                        "id": i,
                        "group": d["group"],
                        "kernel": f,
                        "rule": rule,
                        "reference": ref,
                        "trials": " ".join(map(str, ids)),
                        "chosen": winner,
                        "purchases": 1 + len(ids),
                        "failed": sum(t[j] <= 0 for j in [ref, *ids]),
                        "admitted": admit,
                        "speed": speed,
                    }
                )
    return rows


def frontier(devices, rows):
    points = {}
    logs = {}
    for rule in sorted({row["rule"] for row in rows}):
        block = [r for r in rows if r["rule"] == rule]
        pairs = {(r["id"], r["kernel"]) for r in block}
        if len(block) != len(pairs) or len(block) != len(devices) * len(KERNELS):
            raise ValueError("missing task")
        costs = sum(r["purchases"] for r in block)
        if rule.startswith(("probes", "fixed")):
            costs += 6 * len(devices)
        logs[rule] = np.asarray(
            [
                st.fmean(math.log(r["speed"]) for r in block if r["id"] == d["id"])
                for d in devices
            ]
        )
        points[rule] = {
            "speed": math.exp(float(logs[rule].mean())),
            "admissions": sum(r["admitted"] for r in block),
            "failures": sum(r["failed"] for r in block),
            "lookups": costs,
        }
    idx = boot_index(devices)
    for m in ("probes", "fixed", "probes_extra", "fixed_extra"):
        delta = logs[m] - logs["hardware"]
        low, high = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
        points[m]["ratio_to_direct"] = math.exp(float(delta.mean()))
        points[m]["ratio_ci95"] = [math.exp(low), math.exp(high)]
    return points


def score(panel, issued, outcomes, out):
    truth = outcomes["rows"]
    devices = panel["devices"]
    if set(truth) != {d["id"] for d in devices} or any(
        set(r) != set(KERNELS) for r in truth.values()
    ):
        raise ValueError("operator leakage")
    n = sum(len(t) for r in truth.values() for t in r.values())
    if outcomes["values"] != n:
        raise ValueError("wrong label count")
    rows = predictions(panel, issued, truth)
    decisions = portfolio(panel, issued, truth)
    summary = {
        "scope": "operator holdout on previously examined devices, archived lookup only",
        "profiles": len(devices),
        "values": n,
        "forecasts": n * len(METHODS),
        "prediction": forecast_summary(devices, rows),
        "search": frontier(devices, decisions),
        "gpu_action": "keep",
    }
    out.mkdir(parents=True, exist_ok=True)
    csvfile(out / "errors.csv", rows)
    csvfile(out / "decisions.csv", decisions)
    save(out / "summary.json", summary)
    return summary
