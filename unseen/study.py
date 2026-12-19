"""Lock operator predictions, then read a restricted view of the original archive."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from atlas.core import ROOT, digest, file_hash, read, save
from portability.archive import CAL, PANEL, get, put
from portability.study import (
    CALIBRATION,
    PREP,
    check_slice,
    committed,
    git,
    training,
    verify,
)

from .forecast import Projection, forecast, orders
from .panel import DATA, DESIGN, HERE, extract
from .score import score

META = HERE / "panel.json"
LOCK = HERE / "freeze.json"
PRED = DATA / "predictions.json.gz"
STAMP = DATA / "opening.json"
TARGET = DATA / "observed.json.gz"


def inputs():
    if (
        verify() != DESIGN["previous_lock"]
        or file_hash(PANEL) != DESIGN["existing_panel"]
    ):
        raise ValueError("changed anchor experiment")
    listed = sorted(
        [
            *HERE.glob("*.py"),
            HERE / "reservation.json",
            META,
            HERE / "design.md",
            ROOT / "tests/test_unseen.py",
            ROOT / "portability/freeze.json",
            CALIBRATION,
        ]
    )
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in listed}


# SHA-256 of the 65-profile calibration rows recorded with the pre-score
# forecasts in 0eacf25e266718cc4a949bbdc11c4646e0655211.
VIEWS = "73fbebc4c7f717d6b4ff33bdbf5670445bf9fa4c0b827a1cb46b6955967f2675"


def check_calibration(old, probes, plans):
    check_slice(old, probes, "calibration", plans)
    if digest(probes["rows"]) != VIEWS:
        raise ValueError("historical calibration changed")


def assemble():
    panel = read(META)
    old, source = training()
    if panel["reservation"] != digest(DESIGN):
        raise ValueError("panel mismatch")
    sources = [d for d in old["devices"] if d["group"] == "source"]
    targets = {d["id"]: d for d in old["devices"] if d["group"] != "source"}
    for d in panel["devices"]:
        earlier = targets[d["id"]]
        if dict(d, sections=earlier["sections"]) != earlier or set(
            d["sections"].values()
        ) & set(earlier["sections"].values()):
            raise ValueError("overlap or changed descriptor")
    model = Projection(
        sources,
        {f: old["catalogs"][f] for f in CAL},
        {i: {f: r[f] for f in CAL} for i, r in source.items()},
        panel["catalogs"],
    )
    if model.plans != read(PREP)["plans"]:
        raise ValueError("changed probes")
    probes = get(CALIBRATION)
    check_calibration(old, probes, model.plans)
    views = {d["id"]: probes["rows"][d["id"]] for d in panel["devices"]}
    for row in views.values():
        if set(row) != set(CAL):
            raise ValueError("unknown calibration table")
        for f in CAL:
            selected = {j for p in model.plans.values() for j in p[f]}
            if {j for j, v in enumerate(row[f]) if v is not None} != selected:
                raise ValueError("calibration mask changed")
            if any(not np.isfinite(row[f][j]) or row[f][j] <= 0 for j in selected):
                raise ValueError("expected complete original calibration")
    return model, panel, views


def propose():
    model, panel, views = assemble()
    devices = panel["devices"]
    forecasts = forecast(model, devices, views)
    return {
        "panel": digest(panel),
        "plans": model.plans,
        "neutral": model.base,
        "predictions": forecasts,
        "portfolios": orders(model, devices, forecasts),
    }


def issue():
    if any(f.exists() for f in (LOCK, PRED, STAMP, TARGET)):
        raise ValueError("existing reservation stage")
    files = inputs()
    committed(files)
    if git("status", "--porcelain", "--", *files):
        raise ValueError("uncommitted inputs")
    pred = propose()
    put(PRED, pred)
    record = {
        "design_revision": git("rev-parse", "HEAD"),
        "inputs": files,
        "numpy": np.__version__,
        "offers": digest(pred),
        "object": file_hash(PRED),
    }
    save(LOCK, dict(record, lock=digest(record)))
    return digest(record)


def check():
    lock = read(LOCK)
    fixed = get(PRED)
    if (
        lock["lock"] != digest({k: v for k, v in lock.items() if k != "lock"})
        or lock["inputs"] != inputs()
    ):
        raise ValueError("operator study seal mismatch")
    if (
        lock["object"] != file_hash(PRED)
        or digest(fixed) != lock["offers"]
        or fixed != propose()
    ):
        raise ValueError("different forecast or offer")
    return lock, fixed


def open_labels(raw):
    lock, _ = check()
    if TARGET.exists() or STAMP.exists():
        raise ValueError(
            "opening already recorded. Inspect it and use report for replay"
        )
    committed([*lock["inputs"], LOCK, PRED])
    if file_hash(raw) != DESIGN["compressed_object"]["sha256"]:
        raise ValueError("different archive")
    STAMP.touch(exist_ok=False)
    save(
        STAMP,
        {
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "lock": lock["lock"],
            "predictions": file_hash(PRED),
            "commit": git("rev-parse", "HEAD"),
        },
    )
    put(TARGET, extract(raw, read(META)))
    print("Opened", get(TARGET)["values"], "archived times")


def report(out, raw=None):
    lock, fixed = check()
    log = read(STAMP)
    panel = read(META)
    outcomes = get(TARGET)
    if (
        log["lock"] != lock["lock"]
        or log["predictions"] != file_hash(PRED)
        or outcomes["panel"] != digest(panel)
    ):
        raise ValueError("wrong release")
    if raw is not None and extract(raw, panel) != outcomes:
        raise ValueError("observation drift")
    return score(panel, fixed, outcomes, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["issue", "check", "open", "report"])
    p.add_argument("--raw", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.operation == "issue":
        print("Commit both predictions and seal before evaluating", issue())
    elif args.operation == "check":
        print("Verified", check()[0]["lock"])
    elif args.operation == "open":
        if not args.raw:
            p.error("--raw is required for the initial opening")
        open_labels(args.raw)
    else:
        if not args.out:
            p.error("--out is required")
        result = report(args.out, args.raw)
        print(
            result["values"],
            "archived values, directional test",
            result["prediction"]["overall_pass"],
        )
        print(result["search"])
