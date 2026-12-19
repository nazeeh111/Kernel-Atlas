"""Exercise the whole study with a held-back source vendor only."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from atlas.core import read, save

from .analysis import analyze
from .archive import CAL, PANEL, SOURCE, TASKS, get
from .portfolio import build
from .predict import MODES, Predictor, failed_calibrations, forecasts
from .selection import choose


def practice(out, vendor):
    panel = read(PANEL)
    src = get(SOURCE)["rows"]
    dev = [d for d in panel["devices"] if d["group"] == "source"]
    training = {d["id"]: src[d["id"]] for d in dev if d["vendor"] != vendor}
    held = [dict(d, group=d["arch"]) if d["vendor"] == vendor else d for d in dev]
    work = dict(panel, devices=held, groups=dict(Counter(d["group"] for d in held)))
    p = Predictor(work, training, "familiar")
    cal, truth = {}, {}
    for d in p.targets:
        i = d["id"]
        cal[i] = {
            f: [
                t if any(j in plans[f] for plans in p.plans.values()) else None
                for j, t in enumerate(src[i][f])
            ]
            for f in CAL
        }
        truth[i] = {f: src[i][f] for f in TASKS}
    # A single-vendor practice subset may not include every training architecture.
    decisions = choose(work, training)
    forecast = forecasts(work, training, cal)
    bets = build(work, training, forecast, decisions)
    summary = analyze(
        work,
        {
            "forecasts": forecast,
            "portfolios": bets,
            "failures": failed_calibrations(cal, p.plans),
        },
        truth,
        out,
    )
    save(out / "selection.json", decisions)
    for mode in MODES:
        print(
            vendor,
            mode,
            {
                k: round(r["error"], 6)
                for k, r in summary["prediction"][mode]["estimates"].items()
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    for v in ("Amd", "Nvidia"):
        practice(a.out / v, v)
