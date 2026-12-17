"""Independent end-to-end readback of all historical RTX 2080 Ti forecast scores.

Uses only the Python standard library. The original estimator and report routines
are not imported. Supply --raw to cross-check the original Git objects as well.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import statistics as st
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
FOLDER = BASE / "traces/replication"
RESULTS = BASE / "results/replication"
TARGET = "RTX_2080_Ti"


def read(path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def same(a, b):
    if a is None or b is None:
        match = a is b
    elif type(a) in (int, float) and type(b) in (int, float):
        match = math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-13)
    else:
        match = a == b and type(a) is type(b)
    if not match:
        raise ValueError(f"changed result {a!r}, {b!r}")


def median(row, initial):
    point = row["time_ms"]
    seq = row["times_ms"]
    if type(point) not in (int, float) or not math.isfinite(point) or point <= 0:
        return None
    if (initial and len(seq) < 5) or (not initial and len(seq) < 10):
        return None
    if not all(
        type(n) in (int, float) and n > 0 and math.isfinite(n)
        for n in (seq[:5] if initial else seq)
    ):
        return None
    return st.median(seq[:5] if initial else seq[5:])


def load(family, folder):
    name = family + "_" + TARGET + ".json.gz"
    panel = read(FOLDER / "target" / name)
    same(len(panel["rows"]), 16 * 176)
    same(len(set(panel["keys"])), 16 * 176)
    if folder is not None:
        payload = (folder / name).read_bytes()
        record = read(BASE / "replication/reservation.json")["files"][TARGET][family]
        same(
            hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest(),
            record["blob"],
        )
        full = json.loads(gzip.decompress(payload))
        same(full["device_name"], panel["reported_name"])
        same(full["problem_size"], panel["shape"])
        same(full["kernel_name"], panel["kernel"])
        source = full["cache"]
        for key, row in zip(panel["keys"], panel["rows"], strict=True):
            data = dict(zip(panel["params"], key.split(","), strict=True))
            k = ",".join(data[p] for p in full["tune_params_keys"])
            raw = source.get(k, {})
            same(raw.get("time"), row["time_ms"])
            same(raw.get("times", []), row["times_ms"])
            for field, val in row["components_ms"].items():
                same(val, raw.get(field))
    return panel


def target(panel, index):
    segment = panel["rows"][index * 176 : (index + 1) * 176]
    bank = [(median(r, True), i) for i, r in enumerate(segment[:16])]
    _, j = min((v, i) for v, i in bank if v is not None)
    ref = median(segment[j], False)
    if ref is None:
        raise ValueError("missing reference")
    return {
        i: None if (t := median(segment[i], False)) is None else math.log(ref) - math.log(t)
        for i in range(48, 176)
    }


def interval(diffs):
    rng = random.Random(55817)
    bs = sorted(st.fmean(rng.choices(diffs, k=16)) for _ in range(5000))
    values = st.quantiles(bs, n=40, method="inclusive")
    return values[0], values[-1]


def audit(raw=None):
    scores = read(RESULTS / "scores.json.gz")
    main = read(RESULTS / "report.json")
    families = ("gemm", "convolution", "pnpoly")
    conditions = ("familiar", "withheld")
    tables = {k: load(k, raw) for k in families}
    methods = ("source", "specs", "fixed", "greedy", "RTX_3060_laptop", "RTX_3090")
    published = {(x["panel"], x["family"], x["condition"]): x["scores"] for x in scores}
    same(len(published), 96)
    same(len(scores), 96)
    losses = {}
    ok = 0
    count = 0
    for i in range(16):
        issued = read(FOLDER / "forecasts" / f"panel-{i:02d}.json.gz")
        for rec in issued["forecasts"]:
            f, c = rec["family"], rec["condition"]
            gold = target(tables[f], i)
            original = rec["predictions"]
            scored = published[i, f, c]
            same(len(scored), 128)
            for probes in rec["probes"].values():
                same(len(probes), 6)
                same(len({(q["family"], q["index"]) for q in probes}), 6)
                if any(q["family"] == f or not 16 <= q["index"] < 48 for q in probes):
                    raise ValueError("probe boundary")
            for j, (pred, result) in enumerate(zip(original, scored, strict=True), 48):
                same(pred["index"], j)
                same(result["index"], j)
                same(result["observed"], gold[j])
                for method in methods:
                    same(pred[method], result[method])
                ok += int(gold[j] is not None)
                count += 1
            for method in methods:
                losses[c, f, i, method] = st.fmean(
                    abs(row[method] - gold[row["index"]])
                    for row in original
                    if gold[row["index"]] is not None
                )
    same(len(losses), 96 * 6)
    for group in main["groups"]:
        f = group["family"]
        panel_means = [
            losses[group["condition"], name, i, group["method"]]
            for i in range(16)
            for name in families
            if f in (name, "all")
        ]
        same(group["mae"], st.fmean(panel_means))
    passed = []
    for trial in main["comparisons"]:
        c = trial["condition"]
        if c not in conditions:
            raise ValueError("unknown condition")
        diffs = [
            st.fmean(
                losses[c, f, i, "greedy"] - losses[c, f, i, trial["control"]] for f in families
            )
            for i in range(16)
        ]
        ci = interval(diffs)
        same(trial["estimate"], st.fmean(diffs))
        same(ci[0], trial["interval"][0])
        same(ci[1], trial["interval"][1])
        same(ci[1] < 0, trial["improves"])
        if c == "familiar" and trial["control"] in ("specs", "source"):
            passed.append(ci[1] < 0)
    same(len(passed), 2)
    same(main["criterion_met"], all(passed))
    return dict(
        distinct_schedules=count // 2,
        valid=ok // 2,
        invalid=(count - ok) // 2,
        forecasts=count * len(methods),
        panels=16,
        groups=len(main["groups"]),
        intervals=len(main["comparisons"]),
        criterion=all(passed),
        target_objects_checked=len(tables) if raw else 0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = audit(args.raw)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result)
