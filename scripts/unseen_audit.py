"""Independent readback of the new operator experiment. No estimator imports."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.portable_audit import check, equal, identity, read, sha

ROOT = Path(__file__).resolve().parents[1]
U = ROOT / "unseen"
T = ROOT / "traces/unseen"
REPORT = ROOT / "results/unseen"
FAMILIES = {
    "dot": ("Xdot", "XdotEpilogue"),
    "related": ("TransposePadMatrix", "Xgemv", "XgemvFastRot"),
}
METHODS = ("source", "hardware", "probes", "fixed", "shuffled")
RULES = (
    "source",
    "hardware",
    "probes",
    "fixed",
    "grid",
    "scratch",
    "probes_extra",
    "fixed_extra",
)


def upstream(raw, meta, actual):
    cfg = read(U / "reservation.json")["compressed_object"]
    src = raw.read_bytes()
    check(sha(src) == cfg["sha256"], "wrong object")
    parts = gzip.decompress(src).split(b"\n    {\n")
    check(len(parts) == 10830, "raw layout")
    count = 0
    for d in meta["devices"]:
        for name, section in d["sections"].items():
            raw = parts[section + 1].split(b"\n    }", 1)[0]
            data = json.loads(b"{" + raw + b"}")
            cat = meta["catalogs"][name]
            check(
                data["kernel"] == name
                and data["precision"] == "32"
                and data["parameter_names"] == cat["fields"]
                and data["kernel_family"] == cat["family"]
                and {k: v for k, v in data.items() if k.startswith("arg_")}
                == cat["args"],
                "kernel identity",
            )
            check(
                (int(data["device_compute_units"]), int(data["device_core_clock"]))
                == (d["cu"], d["mhz"]),
                "device identity",
            )
            index = defaultdict(list)
            for k, v in data["results"]:
                index[k].append(v)
            for key, label in zip(cat["keys"], actual[d["id"]][name], strict=True):
                values = index[key]
                check(len(values) == 1, "missing or repeated configuration")
                x = values[0]
                check(
                    label == (x if math.isfinite(x) and x > 0 else 0), "label mismatch"
                )
                count += 1
    return count


def check_forecasts(panel, book, truth, published, resample):
    with (REPORT / "errors.csv").open(newline="") as stream:
        errors = list(csv.DictReader(stream))
    found = {(r["id"], r["kernel"], r["method"]): r for r in errors}
    check(len(found) == len(errors), "duplicate forecast result")
    count = 0
    missing = {
        i for i, d in truth.items() if any(t <= 0 for vals in d.values() for t in vals)
    }
    check(set(published["missing"]) == missing, "missing profiles")
    devices = [d for d in panel["devices"] if d["id"] not in missing]
    if resample:
        import numpy as np

        rng = np.random.default_rng(825413)
        strata = defaultdict(list)
        for j, d in enumerate(devices):
            strata[d["group"]].append(j)
        # Draw from a group-local list, then translate back to global indices.
        draws = np.concatenate(
            [
                np.array(g)[rng.integers(0, len(g), (10000, len(g)))]
                for g in strata.values()
            ],
            axis=1,
        )
    passes = []
    for family, ops in FAMILIES.items():
        rows = published["families"][family]
        by_method = {}
        for m in METHODS:
            losses = []
            harms = 0
            for d in panel["devices"]:
                i = d["id"]
                terms = []
                for f in ops:
                    row = found.pop((i, f, m))
                    p = book["predictions"][i][m][f]
                    t = truth[i][f]
                    count += len(p)
                    ref = book["neutral"][f]
                    best = max(range(len(p)), key=p.__getitem__)
                    check(
                        (int(row["neutral"]), int(row["chosen"])) == (ref, best),
                        "predicted schedule",
                    )
                    if min(t) <= 0:
                        check(
                            row["valid"] == "False" and row["mae"] == "",
                            "incomplete score",
                        )
                        continue
                    loss = st.fmean(
                        abs(v + math.log(t[j]) - math.log(t[ref]))
                        for j, v in enumerate(p)
                        if j != ref
                    )
                    equal(loss, float(row["mae"]))
                    harm = t[best] > t[ref] * 1.03
                    check(row["harmful"] == str(harm), "harm flag")
                    if i not in missing:
                        harms += harm
                        terms.append(loss)
                if i not in missing:
                    losses.append(st.fmean(terms))
            by_method[m] = losses
            equal(st.fmean(losses), rows["methods"][m]["mae"])
            check(harms == rows["methods"][m]["harmful"], "harm count")
        good = not missing
        for m in ("hardware", "source", "fixed", "shuffled"):
            diff = [
                a - b for a, b in zip(by_method["probes"], by_method[m], strict=True)
            ]
            target = rows["contrasts"][m]
            equal(st.fmean(diff), target["mean"])
            if resample:
                ordered = sorted(np.asarray(diff)[draws].mean(axis=1).tolist())
                for q, want in zip(
                    (0.025, 0.975, 0.9875),
                    (*target["ci95"], target["upper_adj"]),
                    strict=True,
                ):
                    i = 9999 * q
                    j = int(i)
                    equal(ordered[j] + (i - j) * (ordered[j + 1] - ordered[j]), want)
            if m in ("source", "hardware"):
                good &= target["upper_adj"] < 0
        check(good == rows["pass"], "directional decision")
        passes.append(good)
    check(not found and all(passes) == published["overall_pass"], "incomplete result")
    return count


def check_orders(panel, book, truth, summary):
    with (REPORT / "decisions.csv").open(newline="") as stream:
        decisions = list(csv.DictReader(stream))
    records = {(r["id"], r["kernel"], r["rule"]): r for r in decisions}
    check(len(records) == len(decisions), "duplicate selection")
    for rule in RULES:
        kind = rule.split("_")[0]
        prices = accepted = failures = 0
        ratios = []
        for d in panel["devices"]:
            i = d["id"]
            plan = book["portfolios"][i]
            spent = 6 if kind in ("fixed", "probes") else 0
            for f in d["sections"]:
                row = records.pop((i, f, rule))
                base = plan["reference"][f]
                n = (
                    1
                    if rule in ("fixed", "probes")
                    else 2 + int(f == plan["extra"][kind])
                )
                trial = plan["order"][kind][f][:n]
                check(
                    list(map(int, row["trials"].split())) == trial
                    and len(set(trial + [base])) == n + 1,
                    "different order",
                )
                check(
                    int(row["reference"]) == base and int(row["purchases"]) == n + 1,
                    "price",
                )
                spent += 1 + n
                t = truth[i][f]
                failed = sum(t[j] <= 0 for j in [base, *trial])
                failures += failed
                best = base
                for j in trial:
                    if (
                        t[base] > 0
                        and t[j] > 0
                        and t[base] / t[j] >= 1.03
                        and t[j] < t[best]
                    ):
                        best = j
                ratio = 1 if best == base else t[base] / t[best]
                check(
                    int(row["chosen"]) == best
                    and row["admitted"] == str(best != base)
                    and int(row["failed"]) == failed,
                    "admission",
                )
                equal(float(row["speed"]), ratio)
                accepted += best != base
                ratios.append(ratio)
            check(spent == (22 if rule.endswith("_extra") else 16), "overspend")
            prices += spent
        equal(st.geometric_mean(ratios), summary[rule]["speed"])
        check(
            [prices, accepted, failures]
            == [summary[rule][k] for k in ("lookups", "admissions", "failures")],
            "price or admissions",
        )
    check(not records, "unknown purchase")
    return len(decisions)


def audit(raw=None, resample=False):
    panel = read(U / "panel.json")
    freeze = read(U / "freeze.json")
    opening = read(T / "opening.json")
    book = read(T / "predictions.json.gz")
    actual = read(T / "observed.json.gz")
    results = read(REPORT / "summary.json")
    check(
        freeze["offers"] == identity(book) and freeze["lock"] == opening["lock"],
        "changed forecasts",
    )
    check(
        identity(panel) == book["panel"] == actual["panel"], "different device cohort"
    )
    check(results["gpu_action"] == "keep", "unverified hardware replacement")
    n = upstream(raw, panel, actual["rows"]) if raw else None
    if n is not None:
        check(
            n == actual["values"] == results["values"] == 4410,
            "incomplete upstream read",
        )
    forecasts = check_forecasts(
        panel, book, actual["rows"], results["prediction"], resample
    )
    decisions = check_orders(panel, book, actual["rows"], results["search"])
    return {
        "upstream": n,
        "forecasts": forecasts,
        "decisions": decisions,
        "bootstrap_endpoints": 24 if resample else None,
        "gpu_action": "keep",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--resample", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = audit(args.raw, args.resample)
    if args.out:
        args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(data)
