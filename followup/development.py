"""Choose the trial quota and a layout penalty on three W6600 simulation draws."""

from __future__ import annotations

import argparse
import math
import statistics as st
from dataclasses import asdict
from itertools import product
from pathlib import Path

from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import ROOT, digest, file_hash, save
from atlas.experiment import SOURCE, point
from atlas.freeze import verify
from atlas.simulator import DESIGN, Scenario
from followup.allocation import Plan
from followup.evaluate import allocate, check_run

SEEDS = (DESIGN["seed"], 46001, 46011)
GRID = tuple(Plan(q, h) for q, h in product((88, 104, 116), (0.0, 0.08)))
CEILING = 300.0


def key():
    return digest(
        [
            verify()["root"],
            [
                file_hash(ROOT / "followup" / (name + ".py"))
                for name in ("allocation", "evaluate", "development")
            ],
        ]
    )


def design(seed, plan):
    sc = Scenario("W6600", seed, load_panel(SOURCE)["calibration"])
    run = allocate(sc, plan)
    check_run(run)
    return run


def select(rows):
    for row in rows:
        row["eligible"] = row["peak_gpu_s"] <= CEILING
    return max(
        rows,
        key=lambda r: (
            r["eligible"],
            r["mean_utility"] if r["eligible"] else -r["peak_gpu_s"],
            -r["mean_gpu_s"],
            -r["plan"]["trials"],
            -r["plan"]["packed_penalty"],
        ),
    )


def run(out: Path, full=False):
    identity = key()
    rows = []
    for plan in GRID:
        events = []
        for seed in SEEDS:
            label = digest([identity, seed, asdict(plan)])
            path = out / f"{seed}-{plan.trials}-{int(100 * plan.packed_penalty)}.json.gz"
            if path.exists():
                doc = load_panel(path)
                if doc["design"] != label:
                    raise ValueError("different development design")
                trace = doc["run"]
                check_run(trace)
                if full:
                    equivalent(design(seed, plan), trace)
            else:
                trace = design(seed, plan)
                store_panel(path, dict(design=label, run=trace))
            if trace["device"] != "W6600" or trace["seed"] != seed or trace["plan"] != asdict(plan):
                raise ValueError("unexpected selection input")
            events.append(dict(seed=seed, **point(trace, 8)))
            print(
                seed,
                plan.trials,
                plan.packed_penalty,
                events[-1]["speed"],
                events[-1]["accepted"],
                events[-1]["gpu_seconds"],
                flush=True,
            )
        rows.append(
            dict(
                plan=asdict(plan),
                events=events,
                mean_utility=st.fmean(math.log(e["speed"]) + e["coverage"] for e in events),
                mean_gpu_s=st.fmean(e["gpu_seconds"] for e in events),
                peak_gpu_s=max(e["gpu_seconds"] for e in events),
            )
        )
    winner = select(rows)
    return dict(protocol=identity, ceiling_s=CEILING, selected=winner["plan"], trials=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    result = run(args.out, args.full)
    save(args.out / "selection.json", result)
    print("Selected", result["selected"])
