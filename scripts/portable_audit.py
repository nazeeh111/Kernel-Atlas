"""Independent standard-library reader for the CLBlast experiment.

No dependency on the estimator or its scoring code. Use --raw for a second,
section-oriented reconstruction directly from the published gzip object.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "portability"
T = ROOT / "traces/portability"
P = ROOT / "results/portability"
ORDERS = (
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
ESTIMATORS = ("hardware", "source", "probes", "fixed", "shuffled")
MODES = ("familiar", "withheld")


def read(p):
    return json.loads(
        gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    )


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def identity(data):
    return sha(
        json.dumps(
            data, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
    )


def check(cond, what):
    if not cond:
        raise ValueError(what)


def equal(a, b):
    if a is None or b is None:
        check(a is b, "missing observation")
    else:
        check(
            math.isclose(float(a), float(b), abs_tol=2e-10, rel_tol=2e-10),
            f"mismatch {a} {b}",
        )


def parse_rows(name):
    with (P / name).open(newline="") as stream:
        yield from csv.DictReader(stream)


def verify_archive(raw, panel, rows):
    """Split on JSON section boundaries. Never decode unselected sections."""
    obj = read(MET / "reservation.json")
    check(sha(raw.read_bytes()) == obj["sha256"], "wrong gzip object")
    blocks = gzip.decompress(raw.read_bytes()).split(b"\n    {\n")
    check(len(blocks) == 10830, "unexpected raw section layout")
    count = 0
    for d in panel["devices"]:
        i = d["id"]
        for op, idx in d["sections"].items():
            cat = panel["catalogs"][op]
            section = blocks[1 + idx].split(b"\n    }", 1)[0]
            doc = json.loads(b"{" + section + b"}")
            check(
                doc["kernel_family"] == op
                and doc["kernel"] == cat["kernel"]
                and doc["parameter_names"] == cat["fields"]
                and doc["precision"] == "32"
                and {k: v for k, v in doc.items() if k.startswith("arg_")}
                == cat["args"],
                "raw operator",
            )
            check(
                int(doc["device_compute_units"]) == d["cu"]
                and int(doc["device_core_clock"]) == d["mhz"],
                "raw device",
            )
            by_key = defaultdict(list)
            for k, t in doc["results"]:
                by_key[k].append(t)
            for k, value in zip(cat["keys"], rows[i][op], strict=True):
                check(len(by_key[k]) == 1, "not a unique setting")
                if value is None:
                    continue
                cur = by_key[k][0]
                check(
                    value == (cur if cur > 0 and math.isfinite(cur) else 0),
                    "different raw duration",
                )
                count += 1
    return count


def error_check(truth, forecasts, summary, targets, tasks):
    # Reconstruct neutral-setting contrasts directly from the issued forecasts
    # and every recorded duration. Compare on the exact non-anchor denominator.
    per_device = defaultdict(dict)
    n = 0
    for r in parse_rows("errors.csv"):
        i, f, m, a = [r[k] for k in ("device", "op", "regime", "method")]
        times = truth[i][f]
        p = forecasts[m][i][a][f]
        ref = int(r["anchor"])
        valid = [j for j, x in enumerate(times) if x > 0 and j != ref]
        check(
            p[ref] == 0 and len(p) == len(times) == int(r["settings"]),
            "anchor or catalog",
        )
        best = p.index(max(p))
        check(best == int(r["prediction"]), "top proposal")
        check(f not in per_device[m, a, i], "duplicated error")
        ok = times[ref] > 0 and valid
        loss = (
            st.fmean(abs(math.log(times[ref] / times[j]) - p[j]) for j in valid)
            if ok
            else None
        )
        equal(loss, float(r["mae"]) if r["mae"] else None)
        per_device[m, a, i][f] = loss
        n += len(p)
        ratio = times[ref] / times[best] if ok and times[best] > 0 else 1.0
        equal(ratio, r["top_ratio"])
        check((ratio < 1 / 1.03) == (r["harmful"] == "True"), "harm sign")
    check(n == summary["predicted"] == 252200, "forecast count")
    for m in MODES:
        group = summary["prediction"][m]
        losses = {}
        for a in ESTIMATORS:
            scores = {}
            for i in targets:
                row = per_device[m, a, i]
                check(set(row) == set(tasks), "missing forecast")
                if None not in row.values():
                    scores[i] = st.fmean(row.values())
            losses[a] = scores
            equal(
                st.fmean(scores.values()) if scores else None,
                group["estimates"][a]["error"],
            )
        for a, v in group["paired"].items():
            diff = [losses["probes"][i] - y for i, y in losses[a].items()]
            equal(st.fmean(diff), v["mean"])
            equal(sum(x < 0 for x in diff), v["improved"])
        gate = (
            not summary["failed"]
            and not summary["calibration_failures"]["probes"]
            and all(group["paired"][a]["upper_adj"] < 0 for a in ("source", "hardware"))
        )
        check(gate is group["criterion"], "wrong directional verdict")
    return n


def budget_check(truth, book, prep, failures, targets, tasks):
    points = defaultdict(dict)
    count = 0
    for r in parse_rows("decisions.csv"):
        i, f, m, rule = [r[k] for k in ("device", "op", "regime", "rule")]
        cap = int(r["cap"])
        plan = book["portfolios"][m][i][f]
        t = truth[i][f]
        ref = book["forecasts"][m][i]["source"][f]
        incumbent = ref.index(max(ref))
        check(
            int(r["reference"]) == incumbent == plan["reference"], "incumbent changed"
        )
        route = (
            prep["selection"][m]["targets"][i]["decision"]
            if rule == "selective"
            else rule
        )
        check(route == r["route"], "route changed")
        debit = "probes" if route == "stopping" else route
        shared = 6 if debit in ("probes", "fixed") else 0
        k = (cap - shared - 6) // 6
        if route == "stopping":
            stop = next((j for j, x in enumerate(plan["probe_utility"]) if x < 0.01), 7)
            k = min(k, stop)
        proposed = plan["order"][route][:k]
        check(
            len(set(proposed)) == len(proposed) == int(r["proposals"]) == k
            and incumbent not in proposed,
            "trial prefix",
        )
        selected = incumbent
        if t[incumbent] > 0:
            for j in proposed:
                if t[j] > 0 and t[incumbent] / t[j] >= 1.03 and t[j] < t[selected]:
                    selected = j
        check(
            int(r["selected"]) == selected
            and (selected != incumbent) == (r["admitted"] == "True"),
            "winner changed",
        )
        gain = t[incumbent] / t[selected] if incumbent != selected else 1.0
        equal(gain, r["speed"])
        failed = sum(t[j] <= 0 for j in (incumbent, *proposed))
        equal(failed, r["failed"])
        # Allocate shared charges once to the first task.
        first = f == tasks[0]
        row = points[m, rule, cap]
        check((i, f) not in row, "repeated search result")
        row[i, f] = (
            gain,
            selected != incumbent,
            1 + k + (shared if first else 0),
            failed + (failures[i].get(debit, 0) if first else 0),
        )
        count += 1
    required = {(m, a, c) for m in MODES for a in ORDERS for c in (12, 24, 48)}
    for r in parse_rows("points.csv"):
        key = r["regime"], r["policy"], int(r["cap"])
        check(key in required, "unexpected operating point")
        required.remove(key)
        z = points[key]
        check(
            set(z) == {(i, f) for i in targets for f in tasks},
            "incomplete device suite",
        )
        v, a, c, h = zip(*z.values(), strict=True)
        equal(st.geometric_mean(v), r["speed"])
        for x, k in ((a, "admissions"), (c, "lookups"), (h, "failures")):
            equal(sum(x), r[k])
    check(not required and count == 21060, "missing operating points")
    return count


def audit(raw=None):
    lock = read(MET / "freeze.json")
    check(identity(lock["files"]) == lock["root"], "incorrect freeze")
    for f, h in lock["files"].items():
        check(sha((ROOT / f).read_bytes()) == h, "freeze drift " + f)
    panel = read(MET / "panel.json")
    config = read(MET / "reservation.json")
    src, cal, truth = [
        read(T / (k + ".json.gz"))["rows"] for k in ("source", "calibration", "test")
    ]
    prep = read(T / "training.json")
    book = read(T / "predictions.json.gz")
    check(
        read(T / "scoring.json")["predictions"]
        == sha((T / "predictions.json.gz").read_bytes()),
        "prediction commitment",
    )
    summary = read(P / "summary.json")
    check(
        identity(book) == summary["committed"]
        and identity(truth) == summary["test"]
        and identity(cal) == book["views"]
        and identity(src) == prep["source"],
        "changed artifacts",
    )
    check(
        summary["gpu_hours"] is None
        and summary["generated_coverage"] is None
        and not summary["savings_verified"]
        and summary["gpu_action"] == "keep",
        "release boundary",
    )
    targets = [d["id"] for d in panel["devices"] if d["group"] != "source"]
    check(
        len(targets) == 65
        and len(src) == 52
        and set(cal) == set(truth) == set(targets)
        and not (set(targets) & src.keys()),
        "device split",
    )
    tasks = config["score"]
    failures = defaultdict(dict)
    for i in targets:
        check(
            set(cal[i]) == set(config["calibration"]) and set(truth[i]) == set(tasks),
            "operator split",
        )
        for label, plan in prep["plans"].items():
            z = [cal[i][f][j] for f in config["calibration"] for j in plan[f]]
            check(len(z) == 6 and None not in z, "incomplete probes")
            failures[i][label] = sum(v <= 0 for v in z)
        for f in cal[i]:
            check(
                {j for j, v in enumerate(cal[i][f]) if v is not None}
                == set().union(*(p[f] for p in prep["plans"].values())),
                "extra purchase",
            )
    check(failures == book["failures"], "unbalanced calibration failure")
    measurements = None
    if raw:
        measurements = verify_archive(
            raw, panel, {**src, **{i: {**cal[i], **truth[i]} for i in targets}}
        )
        check(measurements == 53534, "table extraction")
    return {
        "forecasts": error_check(truth, book["forecasts"], summary, targets, tasks),
        "trial_outcomes": budget_check(truth, book, prep, failures, targets, tasks),
        "checked_upstream": measurements,
        "hardware": "unchanged",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit(args.raw)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(report)
