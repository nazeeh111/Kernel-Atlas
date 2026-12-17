"""Choose the final transfer rule using only W6600 simulations."""

from __future__ import annotations

import argparse
import itertools
import math
import statistics as st
from dataclasses import asdict
from pathlib import Path

from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import ROOT, digest, file_hash, read, save
from atlas.experiment import SOURCE, point
from atlas.simulator import Scenario
from followup.development import SEEDS
from followup.experiment import check

from .chooser import Plan
from .evaluate import run, verify

GRID = tuple(Plan(b, p) for b, p in itertools.product((255.0, 283.0), (0.0, 0.35, 0.75)))
FOLDER = ROOT / "traces/challenge/development"
CEILING = 300.0


def identity():
    parent = check()["root"]
    if parent != read(ROOT / "challenge/reservation.json")["previous"]:
        raise ValueError("previous study changed")
    names = ("reservation.json", "chooser.py", "evaluate.py", "development.py")
    return digest([parent, {k: file_hash(ROOT / "challenge" / k) for k in names}])


def key(row):
    # Quality on the prior development distribution, subject to a warm worker cap.
    return (
        row["peak_s"] <= CEILING,
        row["mean_utility"] if row["peak_s"] <= CEILING else -row["peak_s"],
        -row["mean_s"],
        -row["plan"]["target_s"],
        -row["plan"]["rank_weight"],
    )


def evaluate(out, *, full=False, require=False):
    binding = identity()
    calibration = load_panel(SOURCE)["calibration"]
    summaries = []
    logical = []
    for plan in GRID:
        points = []
        for seed in SEEDS:
            name = f"{seed}-{int(plan.target_s)}-{round(plan.rank_weight * 100)}.json.gz"
            path = out / name
            expected = digest([binding, seed, asdict(plan)])
            if not path.exists() and not require:
                measured = run(Scenario("W6600", seed, calibration), plan)
                store_panel(path, dict(id=expected, run=measured))
            record = load_panel(path)
            trace = record["run"]
            if record["id"] != expected or trace["device"] != "W6600" or trace["seed"] != seed:
                raise ValueError("wrong selection episode")
            equivalent(trace["plan"], asdict(plan))
            verify(trace)
            if full:
                equivalent(run(Scenario("W6600", seed, calibration), plan), trace)
            final = point(trace, 16)
            points.append(final)
            logical.append(
                dict(
                    trajectory=name,
                    speed=final["speed"],
                    accepted=final["accepted"],
                    seconds=final["gpu_seconds"],
                    attempts=final["attempts"],
                    failed=final["failed"],
                )
            )
            print(logical[-1], flush=True)
        summaries.append(
            dict(
                plan=asdict(plan),
                mean_utility=st.fmean(math.log(x["speed"]) + x["coverage"] for x in points),
                mean_s=st.fmean(x["gpu_seconds"] for x in points),
                peak_s=max(x["gpu_seconds"] for x in points),
            )
        )
    if len(list(out.glob("*.json.gz"))) != len(logical):
        raise ValueError("incomplete selection records")
    chosen = max(summaries, key=key)
    result = dict(
        criterion="maximum mean log speed plus coverage subject to peak charge, or minimum peak if infeasible",
        binding=binding,
        ceiling_s=CEILING,
        selected=chosen["plan"],
        eligible=chosen["peak_s"] <= CEILING,
        grid=summaries,
        all_runs=logical,
        worker_s=math.fsum(x["seconds"] for x in logical),
        tokens=0,
    )
    path = out / "selected.json"
    if path.exists() or require:
        equivalent(result, read(path))
    else:
        save(path, result)
    print("Selected", result["selected"], "development seconds", result["worker_s"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FOLDER)
    p.add_argument("--full", action="store_true")
    arg = p.parse_args()
    evaluate(arg.out, full=arg.full)
