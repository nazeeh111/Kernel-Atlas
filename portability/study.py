"""One-shot stage writer and read-only replay of the archival experiment."""

from __future__ import annotations

import argparse
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from atlas.core import ROOT, digest, file_hash, read, save

from .analysis import analyze
from .archive import BASE, HERE, PANEL, SOURCE, extract, get, put, selection
from .portfolio import build
from .predict import Predictor, failed_calibrations, forecasts
from .selection import choose
from .stress import INPUTS

LOCK = HERE / "freeze.json"
PREP = BASE / "training.json"
CALIBRATION = BASE / "calibration.json.gz"
OFFERS = BASE / "predictions.json.gz"
TEST = BASE / "test.json.gz"
STAMPS = (BASE / "open.json", BASE / "scoring.json")
DEFAULT = ROOT / "results/portability"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def identity():
    paths = sorted(
        [
            *HERE.glob("*.py"),
            PANEL,
            HERE / "reservation.json",
            HERE / "design.md",
            SOURCE,
            PREP,
            ROOT / "atlas/core.py",
            ROOT / "tests/test_portability.py",
            BASE / "LICENSE",
            *INPUTS,
        ]
    )
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}


def training():
    panel = read(PANEL)
    source = get(SOURCE)
    if source["panel"] != digest(panel) or source["phase"] != "source":
        raise ValueError("source identity mismatch")
    if source["observations"] != sum(
        len(x) for row in source["rows"].values() for x in row.values()
    ):
        raise ValueError("source price mismatch")
    return panel, source["rows"]


def preparation(panel, src):
    plans = Predictor(panel, src, "familiar").plans
    return {
        "panel": digest(panel),
        "source": digest(src),
        "plans": plans,
        "selection": choose(panel, src),
    }


def committed(paths, revision="HEAD"):
    for path in paths:
        path = Path(path)
        if path.is_absolute():
            path = path.relative_to(ROOT)
        if git("rev-parse", f"{revision}:{path}") != git(
            "hash-object", "--no-filters", str(path)
        ):
            raise ValueError("input not committed: " + str(path))


def verify():
    lock = read(LOCK)
    data = identity()
    if lock["files"] != data or lock["root"] != digest(data):
        raise ValueError("study inputs have changed")
    return lock["root"]


def register():
    if any(p.exists() for p in (*STAMPS, LOCK, CALIBRATION, OFFERS, TEST)):
        raise ValueError("already frozen or opened")
    panel, src = training()
    if read(PREP) != preparation(panel, src):
        raise ValueError("training cannot be reproduced")
    files = identity()
    if git("status", "--porcelain", "--", *files):
        raise ValueError("commit all inputs before freezing")
    save(
        LOCK,
        {
            "files": files,
            "root": digest(files),
            "commit": git("rev-parse", "HEAD"),
            "numpy": np.__version__,
        },
    )
    return verify()


def check_slice(panel, data, phase, plans):
    expected = selection(panel, phase, plans)
    if (
        data["panel"] != digest(panel)
        or data["phase"] != phase
        or set(expected) != set(data["rows"])
    ):
        raise ValueError("wrong slice")
    n = 0
    for i, asked in expected.items():
        row = data["rows"][i]
        if set(row) != set(asked):
            raise ValueError("wrong family")
        for f, indices in asked.items():
            x = row[f]
            if (
                len(x) != len(panel["catalogs"][f]["keys"])
                or indices != [j for j, t in enumerate(x) if t is not None]
                or any(
                    type(x[j]) not in (int, float)
                    or not math.isfinite(x[j])
                    or x[j] < 0
                    for j in indices
                )
            ):
                raise ValueError("incorrect purchases")
            n += len(indices)
    if data["observations"] != n:
        raise ValueError("incorrect count")


def predict(panel, src, prep, cal):
    check_slice(panel, cal, "calibration", prep["plans"])
    views = cal["rows"]
    predictions = forecasts(panel, src, views)
    portfolios = build(panel, src, predictions, prep["selection"])
    return {
        "lock": verify(),
        "views": digest(views),
        "failures": failed_calibrations(views, prep["plans"]),
        "forecasts": predictions,
        "portfolios": portfolios,
    }


def open_stage(raw, score):
    idx = int(score)
    phase = "test" if score else "calibration"
    panel, src = training()
    prep = read(PREP)
    target = TEST if score else CALIBRATION
    required = [LOCK, PREP, SOURCE, PANEL]
    stamp = {"phase": phase, "lock": verify()}
    if score:
        required.extend([STAMPS[0], CALIBRATION, OFFERS])
        stamp["predictions"] = file_hash(OFFERS)
        if predict(panel, src, prep, get(CALIBRATION)) != get(OFFERS):
            raise ValueError("predictions changed")
    elif OFFERS.exists() or TEST.exists() or STAMPS[1].exists():
        raise ValueError("calibration has already been consumed")
    committed(required)
    head = git("rev-parse", "HEAD")
    if STAMPS[idx].exists():
        previous = read(STAMPS[idx])
        if previous != {
            **stamp,
            "revision": head,
            "started_utc": previous["started_utc"],
        }:
            raise ValueError("previous opening has different inputs")
    else:
        if target.exists():
            raise ValueError("unattributed existing output")
        save(
            STAMPS[idx],
            dict(
                **stamp,
                revision=head,
                started_utc=datetime.now(timezone.utc).isoformat(),
            ),
        )
    # A process may have stopped after the durable purchase but before prediction.
    # Validate the existing output against the pinned raw slice before recovery.
    data = extract(raw, panel, phase, prep["plans"])
    check_slice(panel, data, phase, prep["plans"])
    if target.exists():
        if get(target) != data:
            raise ValueError("conflicting prior purchase")
    else:
        put(target, data)
    if not score:
        put(OFFERS, predict(panel, src, prep, data))
    print(phase, data["observations"], file_hash(target), flush=True)


def replay(out, raw=None):
    root = verify()
    panel, src = training()
    prep = read(PREP)
    if prep != preparation(panel, src):
        raise ValueError("training has drifted")
    if (
        read(STAMPS[0])["lock"] != root
        or read(STAMPS[1])["lock"] != root
        or read(STAMPS[1])["predictions"] != file_hash(OFFERS)
    ):
        raise ValueError("missing opening identity")
    cal = get(CALIBRATION)
    offers = get(OFFERS)
    if predict(panel, src, prep, cal) != offers:
        raise ValueError("prediction replay mismatch")
    truth = get(TEST)
    check_slice(panel, truth, "test", prep["plans"])
    if raw:
        for phase, path in (
            ("source", SOURCE),
            ("calibration", CALIBRATION),
            ("test", TEST),
        ):
            if extract(raw, panel, phase, prep["plans"]) != get(path):
                raise ValueError("raw evidence differs in " + phase)
    d = analyze(panel, offers, truth["rows"], out)
    print(
        "devices",
        d["devices"],
        "test values",
        d["settings"],
        "forecasts",
        d["predicted"],
    )
    for mode, r in d["prediction"].items():
        print(
            mode,
            "criterion",
            r["criterion"],
            "delta vs hardware",
            r["paired"]["hardware"]["mean"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cmd", choices=("train", "freeze", "calibrate", "score", "check", "replay")
    )
    p.add_argument("--raw", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.cmd == "train":
        if PREP.exists() or LOCK.exists():
            p.error("training already saved")
        save(PREP, preparation(*training()))
    elif a.cmd == "freeze":
        print(register())
    elif a.cmd == "check":
        print(verify())
    elif a.cmd == "replay":
        if not a.out or (a.out.exists() and any(a.out.iterdir())):
            p.error("supply an empty --out directory")
        replay(a.out, a.raw)
    else:
        if not a.raw:
            p.error("missing --raw")
        open_stage(a.raw, a.cmd == "score")
