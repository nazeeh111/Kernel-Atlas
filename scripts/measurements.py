"""Build a self-contained inspection view of paid and unprobed outcomes."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import ROOT, atomic, read
from scripts.report import table

SCORES = ROOT / "results"
MODES = ("familiar", "withheld", "additional")
POLICIES = ("hardware", "probes")
TITLES = {
    "transpose": "Transpose",
    "pad": "Padded copy",
    "xger": "Rank-one update",
    "xgemm": "Matrix product",
    "xgemm_direct": "Direct matrix product",
    "xgemv_fast": "Fast matrix–vector product",
    "Xdot": "Dot product",
    "XdotEpilogue": "Dot epilogue",
    "TransposePadMatrix": "Padded transpose",
    "Xgemv": "Matrix–vector product",
    "XgemvFastRot": "Rotated matrix–vector",
}


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def boolean(x):
    if x not in ("True", "False"):
        raise ValueError("invalid flag")
    return x == "True"


def raw_tables(sub):
    root = ROOT / "traces" / sub

    def get(name):
        return json.loads(gzip.decompress((root / name).read_bytes()))

    return get("predictions.json.gz"), get(
        "observed.json.gz" if sub == "unseen" else "test.json.gz"
    )["rows"]


def bought(record, forecasts, durations, extra, mode, device, op, policy):
    """Show only the released purchases at a cap, in the precommitted order."""
    order = (
        forecasts["portfolios"][device]["order"][policy][op]
        if extra
        else forecasts["portfolios"][mode][device][op]["order"][policy]
    )
    estimates = (
        forecasts["predictions"][device]
        if extra
        else forecasts["forecasts"][mode][device]
    )[policy][op]
    times = durations[device][op]
    incumbent = record[0][2]
    paid = [incumbent, *order[: max(r[1] for r in record)]]
    if len(paid) != len(set(paid)):
        raise ValueError("duplicate measurement")
    for gain, n, base, choice in record:
        if base != incumbent or n >= len(paid):
            raise ValueError("inconsistent prefix")
        best = min(paid[: n + 1], key=times.__getitem__)
        if times[base] / times[best] < 1.03:
            best = base
        if best != choice or not math.isclose(
            times[base] / times[best], gain, rel_tol=1e-12
        ):
            raise ValueError("different selected configuration")
    return [
        [k, math.exp(estimates[k] - estimates[incumbent]), times[incumbent] / times[k]]
        for k in paid
    ]


def read_panel(extra):
    sub = "unseen" if extra else "portability"
    root = SCORES / sub
    meta = read(ROOT / sub / "panel.json")
    config = read(ROOT / sub / "reservation.json")
    ids, op = ("id", "kernel") if extra else ("device", "op")
    tasks = config["operator_holdout"] if extra else config["score"]
    caps = [16] if extra else [12, 24, 48]
    forecasts, durations = raw_tables(sub)
    errors = {}
    budgets = {}
    for r in records(root / "errors.csv"):
        if r["method"] not in POLICIES:
            continue
        if extra:
            ok = boolean(r["valid"])
        else:
            ok = r["valid"] == r["settings"] and not boolean(r["failed"])
        key = (r.get("regime", "additional"), r[ids], r[op], r["method"])
        if not ok or key in errors:
            raise ValueError("requires complete archived support")
        errors[key] = [float(r["mae"]), boolean(r["harmful"])]
    for r in records(root / "decisions.csv"):
        if r["rule"] not in POLICIES:
            continue
        key = (
            r.get("regime", "additional"),
            r[ids],
            r[op],
            r["rule"],
            int(r.get("cap", 16)),
        )
        n = int(r["purchases"]) - 1 if extra else int(r["proposals"])
        s = float(r["speed"])
        picked = int(r["chosen"] if extra else r["selected"])
        ref = int(r["reference"])
        if (
            key in budgets
            or int(r["failed"])
            or (s == 1) != (ref == picked)
            or boolean(r["admitted"]) != (s >= 1.03)
        ):
            raise ValueError("invalid table decision")
        budgets[key] = [s, n, ref, picked]
    result = {}
    for mode in ("additional",) if extra else MODES[:2]:
        devices = []
        for d in meta["devices"]:
            if d["group"] == "source":
                continue
            i = d["id"]
            paired = []
            for op_name in tasks:
                choices = []
                for m in POLICIES:
                    k = (mode, i, op_name, m)
                    decisions = [budgets.pop((*k, b)) for b in caps]
                    paid = bought(
                        decisions, forecasts, durations, extra, mode, i, op_name, m
                    )
                    choices.append([*errors.pop(k), decisions, paid])
                if any(
                    a[2] != b[2]
                    for a, b in zip(choices[0][2], choices[1][2], strict=True)
                ):
                    raise ValueError("different incumbent")
                paired.append(choices)
            devices.append(
                {"id": i, "group": d["group"], "model": d["model"], "pairs": paired}
            )
        result[mode] = {
            "operators": [TITLES[f] for f in tasks],
            "setting": [
                [meta["catalogs"][f]["fields"], meta["catalogs"][f]["keys"]]
                for f in tasks
            ],
            "caps": caps,
            "devices": devices,
        }
    if errors or budgets:
        raise ValueError("unconsumed predictions or decisions")
    return result


def profile(row, index, cap):
    output = {"device": row["id"], "group": row["group"]}
    for j, method in enumerate(POLICIES):
        metrics = [a[j] for a in row["pairs"]]
        measurements = [q[2][index] for q in metrics]
        if sum(1 + v[1] for v in measurements) + (6 if j else 0) != cap:
            raise ValueError("missing lookup")
        output[method + "_mae"] = st.fmean(m[0] for m in metrics)
        output[method + "_speed"] = st.geometric_mean(m[0] for m in measurements)
        output[method + "_admissions"] = sum(m[0] > 1 for m in measurements)
    output["forecast_better"] = output["probes_mae"] < output["hardware_mae"]
    output["speed_direction"] = (
        "win"
        if output["probes_speed"] > output["hardware_speed"]
        else "loss"
        if output["probes_speed"] < output["hardware_speed"]
        else "tie"
    )
    return output


def check(data):
    obs = []
    reports = []
    lookup = records(SCORES / "portability/points.csv")
    operators = read(SCORES / "unseen/summary.json")
    for mode, view in data.items():
        for pos, cap in enumerate(view["caps"]):
            rows = [profile(r, pos, cap) for r in view["devices"]]
            obs.extend({"regime": mode, "cap": cap, **row} for row in rows)
            for method in POLICIES:
                if mode == "additional":
                    target = operators["search"][method]
                else:
                    (target,) = [
                        r
                        for r in lookup
                        if r["regime"] == mode
                        and r["policy"] == method
                        and int(r["cap"]) == cap
                    ]
                if not math.isclose(
                    st.geometric_mean(r[method + "_speed"] for r in rows),
                    float(target["speed"]),
                    rel_tol=1e-12,
                ) or sum(r[method + "_admissions"] for r in rows) != int(
                    target["admissions"]
                ):
                    raise ValueError("profile summary drift")
            good = [r for r in rows if r["forecast_better"]]
            reports.append(
                {
                    "regime": mode,
                    "cap": cap,
                    "profiles": len(rows),
                    "better_forecasts": len(good),
                    **{
                        k: sum(r["speed_direction"] == k for r in rows)
                        for k in ("win", "tie", "loss")
                    },
                    **{
                        "better_then_" + k: sum(r["speed_direction"] == k for r in good)
                        for k in ("win", "tie", "loss")
                    },
                }
            )
    return obs, reports


def overlap():
    """Compare actual proposal sets. Do not count the common incumbent."""
    pairs = {}
    for r in records(SCORES / "unseen/decisions.csv"):
        if r["rule"] not in POLICIES:
            continue
        ids = list(map(int, r["trials"].split()))
        if len(set(ids)) != len(ids) or int(r["reference"]) in ids:
            raise ValueError("repeated entry")
        pairs.setdefault((r["id"], r["kernel"]), {})[r["rule"]] = (
            set(ids),
            float(r["speed"]),
        )
    out = []
    for kernel in sorted({f for _, f in pairs}):
        group = [r for (_, f), r in pairs.items() if f == kernel]
        seen = sum(r["probes"][0] <= r["hardware"][0] for r in group)
        if len(group) != 63 or any(
            len(r["probes"][0]) != 1 or len(r["hardware"][0]) not in (2, 3)
            for r in group
        ):
            raise ValueError("wrong device or proposal count")
        ratios = [r["probes"][1] / r["hardware"][1] for r in group]
        out.append(
            {
                "implementation": kernel,
                "profiles": len(ratios),
                "probe_trial_in_direct": seen,
                "wins": sum(q > 1 for q in ratios),
                "ties": sum(q == 1 for q in ratios),
                "losses": sum(q < 1 for q in ratios),
                "ratio": st.geometric_mean(ratios),
            }
        )
    return out


def attach_prices(data):
    rows = records(SCORES / "diagnostics/duration.csv")
    by_id = {(r["regime"], r["device"], int(r["cap"])): r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate duration")
    for mode, view in data.items():
        for d in view["devices"]:
            d["prices"] = []
            for j, cap in enumerate(view["caps"]):
                r = by_id.pop((mode, d["id"], cap))
                result = profile(d, j, cap)
                if (
                    not math.isclose(
                        float(r["speed_ratio"]),
                        result["probes_speed"] / result["hardware_speed"],
                        rel_tol=1e-12,
                    )
                    or int(r["tasks"]) != len(d["pairs"])
                    or int(r["admission_difference"])
                    != result["probes_admissions"] - result["hardware_admissions"]
                ):
                    raise ValueError("unpaired price")
                d["prices"].append(
                    [
                        int(r["direct_total"]),
                        int(r["probe_total"]),
                        int(r["incumbents"]),
                        boolean(r["matches_both"]),
                    ]
                )
    if by_id:
        raise ValueError("unused price")


def generate(html, tables):
    data = read_panel(False) | read_panel(True)
    rows, reports = check(data)
    if tables:
        tables.mkdir(parents=True, exist_ok=True)
        table(tables / "profile-outcomes.csv", rows)
        table(tables / "discordance.csv", reports)
        table(tables / "trial-overlap.csv", overlap())
    if html:
        attach_prices(data)
        source = ROOT / "explorer"
        doc = (source / "measurements.html").read_text()
        encoded = json.dumps(
            data, ensure_ascii=True, separators=(",", ":"), allow_nan=False
        )
        # Profile strings are rendered by textContent only.
        for key, value in [
            ("DATA", encoded.replace("<", "\\u003c")),
            ("CSS", (source / "measurements.css").read_text()),
            ("JS", (source / "measurements.js").read_text()),
        ]:
            tag = "<!--" + key + "-->"
            if doc.count(tag) != 1:
                raise ValueError("missing template slot")
            doc = doc.replace(tag, value)
        atomic(html, doc)
    print(len(rows), "profile-regime-budget rows", len(reports), "views")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--tables", type=Path)
    args = p.parse_args()
    generate(args.out, args.tables)
