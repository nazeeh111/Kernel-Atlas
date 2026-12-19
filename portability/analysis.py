"""Score forecasts, fixed portfolios, and stopped searches after both commits."""

from __future__ import annotations

import csv
import math
import statistics as st
from collections import defaultdict

import numpy as np

from atlas.core import digest, save

from .archive import TASKS, put
from .portfolio import CAPS, RULES, allowance, calibrations, trials
from .predict import METHODS, MODES, geometry, neutral


def csvfile(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def boot_index(devices):
    rng = np.random.default_rng(825413)
    # Paired cluster resampling. Preserve the registered mix of hardware groups.
    groups = defaultdict(list)
    for j, d in enumerate(devices):
        groups[d["group"]].append(j)
    return np.hstack([rng.choice(g, size=(10000, len(g))) for g in groups.values()])


def contrast(x, devices, indices):
    x = np.array(x, dtype=float)
    if x.shape != (len(devices),) or not np.isfinite(x).all():
        raise ValueError("incomplete paired comparison")
    strata = sorted({d["group"] for d in devices})
    group = np.array([d["group"] for d in devices])
    leave = [float(x[group != g].mean()) for g in strata if (group != g).any()]
    boot = x[indices].mean(axis=1)
    return {
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "improved": int(sum(x < 0)),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "upper_adj": float(np.quantile(boot, 0.9875)),
        "omit_range": [min(leave), max(leave)] if leave else None,
        "by_group": {g: float(x[group == g].mean()) for g in strata},
    }


def forecast_rows(panel, forecasts, actual):
    base = {f: neutral(x) for f, x in geometry(panel).items()}
    for mode in MODES:
        for d in panel["devices"]:
            if d["group"] == "source":
                continue
            i = d["id"]
            for f in TASKS:
                t = np.array(actual[i][f], float)
                if (
                    len(t) != len(panel["catalogs"][f]["keys"])
                    or not np.isfinite(t).all()
                ):
                    raise ValueError("incomplete table")
                ok = t > 0
                r = base[f]
                supported = bool(ok[r] and sum(ok) >= 2)
                # Exclude the trivial exactly-zero response and invalid timings.
                y = np.log(t[r] / t[ok]) if supported else None
                for method in METHODS:
                    pred = np.array(forecasts[mode][i][method][f])
                    if (
                        pred.shape != t.shape
                        or not np.isfinite(pred).all()
                        or pred[r] != 0
                    ):
                        raise ValueError("incorrect forecast identity")
                    j = int(np.argmax(pred))
                    good = bool(ok[j])
                    gain = float(t[r] / t[j]) if good and supported else 1.0
                    yield {
                        "regime": mode,
                        "device": i,
                        "group": d["group"],
                        "op": f,
                        "method": method,
                        "anchor": r,
                        "settings": len(t),
                        "valid": int(sum(ok)),
                        "prediction": j,
                        "mae": float(np.abs(y - pred[ok]).sum() / (sum(ok) - 1))
                        if supported
                        else None,
                        "top_ratio": gain,
                        "harmful": good and gain < 1 / 1.03,
                        "failed": not good,
                        "oracle_fraction": float(t[ok].min() / t[r]) * gain
                        if supported
                        else None,
                    }


def forecasts_summary(rows, devices, index, failures):
    data = defaultdict(list)
    for r in rows:
        data[r["regime"], r["method"], r["device"]].append(r)
    outputs = {}
    incomplete = {r["device"] for r in rows if r["mae"] is None}
    valid = [d for d in devices if d["id"] not in incomplete]
    if valid and incomplete:
        index = boot_index(valid)
    for mode in MODES:
        means = {}
        overview = {}
        for method in METHODS:
            tables = [data[mode, method, d["id"]] for d in devices]
            if any([r["op"] for r in table] != list(TASKS) for table in tables):
                raise ValueError("operator missing or duplicated")
            covered = [t for t in tables if t[0]["device"] not in incomplete]
            means[method] = np.array([st.fmean(x["mae"] for x in t) for t in covered])
            block = [r for t in covered for r in t]
            overview[method] = {
                "error": float(means[method].mean()) if valid else None,
                "top_fraction": math.exp(
                    st.fmean(math.log(r["oracle_fraction"]) for r in block)
                )
                if valid
                else None,
                "by_operator": {
                    f: st.fmean(r["mae"] for r in block if r["op"] == f)
                    if valid
                    else None
                    for f in TASKS
                },
                "harmful": sum(r["harmful"] for r in block),
                "failed": sum(r["failed"] for r in block),
            }
        comparisons = {
            m: contrast(means["probes"] - means[m], valid, index)
            for m in METHODS
            if m != "probes" and valid
        }
        outputs[mode] = {
            "estimates": overview,
            "paired": comparisons,
            "profiles_with_anchor": len(valid),
            "criterion": not incomplete
            and not any(c["probes"] for c in failures.values())
            and all(comparisons[m]["upper_adj"] < 0 for m in ("source", "hardware"))
            and all(r["settings"] == r["valid"] for r in rows if r["regime"] == mode),
        }
    return outputs


def decide(t, ref, proposed):
    # There is no independent confirmation in this archive. A lookup is an
    # idealized oracle. The output can never represent a generated replacement.
    if ref in proposed or len(set(proposed)) != len(proposed):
        raise ValueError("duplicate purchase")
    if t[ref] <= 0:
        return ref, 1.0, False
    valid = [j for j in proposed if t[j] > 0]
    winner = min(valid, key=t.__getitem__, default=ref)
    if t[ref] / t[winner] < 1.03:
        winner = ref
    return winner, t[ref] / t[winner], winner != ref


def portfolios(panel, orders, actual):
    for mode in MODES:
        for d in panel["devices"]:
            if d["group"] == "source":
                continue
            i = d["id"]
            for f in TASKS:
                t = actual[i][f]
                plan = orders[mode][i][f]
                ref = plan["reference"]
                for cap in CAPS:
                    for rule in RULES:
                        effective = plan["choice"] if rule == "selective" else rule
                        order = trials(plan, rule, cap)
                        if rule != "stopping" and len(order) != allowance(
                            effective, cap
                        ):
                            raise ValueError("incomplete prefix")
                        winner, speed, accepted = decide(t, ref, order)
                        yield {
                            "regime": mode,
                            "device": i,
                            "group": d["group"],
                            "op": f,
                            "rule": rule,
                            "route": effective,
                            "cap": cap,
                            "reference": ref,
                            "selected": winner,
                            "proposals": len(order),
                            "failed": int(t[ref] <= 0) + sum(t[j] <= 0 for j in order),
                            "admitted": accepted,
                            "speed": speed,
                            "oracle_fraction": min(v for v in t if v > 0) / t[winner]
                            if t[ref] > 0
                            else None,
                        }


def summarize_search(rows, devices, index, failures):
    data = defaultdict(list)
    for r in rows:
        data[r["regime"], r["rule"], r["cap"], r["device"]].append(r)
    totals = []
    comparisons = {}
    for mode in MODES:
        points = {}
        for cap in CAPS:
            for rule in RULES:
                records = []
                for d in devices:
                    group = data[mode, rule, cap, d["id"]]
                    if [r["op"] for r in group] != list(TASKS):
                        raise ValueError("incomplete suite")
                    cost = (
                        len(TASKS)
                        + calibrations(group[0]["route"])
                        + sum(e["proposals"] for e in group)
                    )
                    if cost > cap or (rule != "stopping" and cost != cap):
                        raise ValueError("lookup budget")
                    records.append(
                        (
                            st.fmean(math.log(r["speed"]) for r in group),
                            sum(r["admitted"] for r in group),
                            cost,
                            sum(r["failed"] for r in group)
                            + failures[d["id"]].get(
                                "probes"
                                if group[0]["route"] == "stopping"
                                else group[0]["route"],
                                0,
                            ),
                            st.fmean(math.log(r["oracle_fraction"]) for r in group)
                            if all(r["oracle_fraction"] is not None for r in group)
                            else np.nan,
                        )
                    )
                z = np.array(records)
                points[rule, cap] = z
                totals.append(
                    {
                        "regime": mode,
                        "policy": rule,
                        "cap": cap,
                        "speed": math.exp(z[:, 0].mean()),
                        "admissions": int(z[:, 1].sum()),
                        "lookups": int(z[:, 2].sum()),
                        "failures": int(z[:, 3].sum()),
                        "oracle_fraction": math.exp(z[:, 4].mean())
                        if np.isfinite(z[:, 4]).all()
                        else None,
                    }
                )
        tests = {}
        for control, cap in (
            ("hardware", 24),
            ("fixed", 24),
            ("scratch", 24),
            ("rank", 24),
            ("grid", 24),
            ("source", 24),
            ("hardware", 48),
            ("scratch", 48),
        ):
            a, b = points["probes", 24], points[control, cap]
            tests[f"{control}_{cap}"] = {
                "log_slowdown": contrast(b[:, 0] - a[:, 0], devices, index),
                "lost_admissions": contrast(
                    (b[:, 1] - a[:, 1]) / len(TASKS), devices, index
                ),
                "matched_both": int(
                    np.sum((a[:, 0] >= b[:, 0]) & (a[:, 1] >= b[:, 1]))
                ),
            }
        a, b = points["stopping", 24], points["probes", 24]
        tests["early_stop"] = {
            "saved": int(sum(b[:, 2] - a[:, 2])),
            "missed": int(sum(b[:, 1] - a[:, 1])),
            "log_slowdown": contrast(b[:, 0] - a[:, 0], devices, index),
        }
        comparisons[mode] = tests
    return totals, comparisons


def analyze(panel, predictions, actual, out):
    from .stress import stress

    out.mkdir(exist_ok=True, parents=True)
    devs = [d for d in panel["devices"] if d["group"] != "source"]
    if set(actual) != {d["id"] for d in devs} or any(
        set(t) != set(TASKS) for t in actual.values()
    ):
        raise ValueError("wrong archive slice")
    index = boot_index(devs)
    errors = list(forecast_rows(panel, predictions["forecasts"], actual))
    failures = predictions["failures"]
    forecasts = forecasts_summary(errors, devs, index, failures)
    results = list(portfolios(panel, predictions["portfolios"], actual))
    points, tests = summarize_search(results, devs, index, failures)
    csvfile(out / "errors.csv", errors)
    csvfile(out / "decisions.csv", results)
    csvfile(out / "points.csv", points)
    noise, draws = stress(devs, predictions["portfolios"], actual)
    put(out / "stress.json.gz", draws)
    summary = {
        "scope": "CLBlast historical replay with an ideal lookup rule and a separate timing sensitivity",
        "devices": len(devs),
        "strata": dict(panel["groups"]),
        "tasks": len(TASKS),
        "settings": sum(len(actual[d["id"]][f]) for d in devs for f in TASKS),
        "calibration_failures": {
            m: sum(r[m] for r in failures.values()) for m in ("fixed", "probes")
        },
        "failed": sum(v <= 0 for t in actual.values() for vs in t.values() for v in vs),
        "predicted": sum(r["settings"] for r in errors),
        "comparisons": tests,
        "prediction": forecasts,
        "stress": noise,
        "source": digest(panel),
        "committed": digest(predictions),
        "test": digest(actual),
        "generated_coverage": None,
        "gpu_hours": None,
        "savings_verified": False,
        "gpu_action": "keep",
    }
    save(out / "summary.json", summary)
    return summary
