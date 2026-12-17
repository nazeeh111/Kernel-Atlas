"""Measure sensitivity to checkpoint noise with fresh common scoring blocks.

These post-selection measurements cannot admit programs or change the primary table.
All latencies and build charges here use the frozen simulation.
"""

from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent, receipt_check, validate_accounting
from atlas.core import ROOT, geomean, save
from atlas.experiment import SOURCE, flatten
from atlas.freeze import verify
from atlas.simulator import DESIGN, Scenario, load_tasks

BLOCKS = 12


def measure():
    lock = verify()
    key_a = lock["primary"]
    key_b = lock["comparison"]
    selections = {}
    folder = ROOT / "traces/test"
    for name, which in (("atlas", key_a), ("reference", key_b)):
        trace = load_panel(folder / (which["policy"] + ".json.gz"))
        if (
            trace["seed"] != DESIGN["target_seed"]
            or trace["policy"] != which["policy"]
            or trace["device"] != "H100"
        ):
            raise ValueError("wrong run")
        validate_accounting(trace)
        receipt_check(trace, folder / "receipts")
        selections[name] = flatten(trace, which["checkpoint"])
    sc = Scenario("H100", DESIGN["target_seed"], load_panel(SOURCE)["calibration"])
    data = []
    for task, a, b in zip(
        load_tasks("test"), selections["atlas"], selections["reference"], strict=True
    ):
        if not task.id == a["task"] == b["task"]:
            raise ValueError("unpaired selections")
        programs = sorted({r["winner"] for r in (a, b) if r["accepted"]})
        if any(sc.invalid(task, code) for code in programs):
            raise ValueError("failed program in selection")
        refs = ("vendor", "compiled")
        compile_s = (
            {
                code: sc.compile_seconds(task, code, "diagnostic-retime")
                for code in [*refs, *programs]
            }
            if programs
            else {}
        )
        ideal = {code: sc.time(task, code) for code in [*refs, *programs]}
        timings = {
            code: [
                sc.timing(task, code, f"common-score-{j}", DESIGN["score_pairs"])
                for j in range(BLOCKS)
            ]
            for code in programs
        }
        data.append(
            dict(
                task=task.id,
                atlas=a["winner"],
                reference=b["winner"],
                compile_s=compile_s,
                ideal_us=ideal,
                blocks=timings,
            )
        )
    return dict(origin="post-selection simulation", root=lock["root"], repeats=BLOCKS, rows=data)


def summarize(data):
    speeds = {"atlas": [], "reference": []}
    measured = {"atlas": [[] for _ in range(BLOCKS)], "reference": [[] for _ in range(BLOCKS)]}
    fees, traces, overlap, shared, distinct = [], [], 0, 0, 0
    for row in data["rows"]:
        fees.extend(row["compile_s"].values())
        both = all(row[m] != "incumbent" for m in speeds)
        overlap += both
        shared += both and row["atlas"] == row["reference"]
        distinct += len(row["blocks"])
        ideal = row["ideal_us"]
        base = min(ideal[k] for k in ("vendor", "compiled"))
        ratios = {"incumbent": [1.0] * BLOCKS}
        for code, blocks in row["blocks"].items():
            ratios[code] = []
            if len(blocks) != BLOCKS:
                raise ValueError("missing scoring interval")
            for block in blocks:
                if any(len(x) != DESIGN["score_pairs"] for x in block.values()):
                    raise ValueError("short block")
                fees.append(1e-6 * sum(map(sum, block.values())))
                ratios[code].append(
                    min(st.median(block[k]) for k in ("vendor", "compiled"))
                    / st.median(block["generated"])
                )
        for mode in speeds:
            code = row[mode]
            speeds[mode].append(1.0 if code == "incumbent" else base / ideal[code])
            for samples, ratio in zip(measured[mode], ratios[code], strict=True):
                samples.append(ratio)
        traces.append(
            dict(
                task=row["task"],
                atlas=row["atlas"],
                reference=row["reference"],
                ideal_log_contribution=math.log(speeds["atlas"][-1] / speeds["reference"][-1])
                / len(data["rows"]),
            )
        )
    waves = [
        geomean(a) / geomean(b)
        for a, b in zip(measured["atlas"], measured["reference"], strict=True)
    ]
    exact = geomean(speeds["atlas"]) / geomean(speeds["reference"])
    return dict(
        kind="post-selection simulation",
        overlap=overlap,
        identical=shared,
        distinct_selected_task_schedules=distinct,
        extra_worker_s=math.fsum(fees),
        tokens=0,
        latent={k: geomean(v) for k, v in speeds.items()},
        latent_ratio=exact,
        speed_ratios=waves,
        gm_ratio=geomean(waves),
        nonnegative_blocks=sum(x >= 1 for x in waves),
        range=[min(waves), max(waves)],
        rows=traces,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    record = measure()
    if args.raw.exists():
        equivalent(record, load_panel(args.raw))
    else:
        store_panel(args.raw, record)
    results = summarize(record)
    save(args.out, results)
    print({k: v for k, v in results.items() if k not in ("rows", "speed_ratios")})
