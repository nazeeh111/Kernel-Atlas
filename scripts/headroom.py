"""Diagnose the opportunity set of the already-open simulation draws.

Only exact model values, including each draw's fixed compiler validity, enter
this calculation. It neither generates new profiles nor offers any code.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel
from atlas.core import ROOT, SCHEDULES, file_hash, read, save
from atlas.experiment import SOURCE
from atlas.simulator import DESIGN, Scenario, load_tasks
from challenge.runs import PAIRS, register
from followup.experiment import DEVICE, SEEDS, registered
from scripts.report import table

MANIFEST = ROOT / "examples/catalog/manifest.json"
DECISIONS = ROOT / "examples/catalog/decisions.csv"


def checked():
    if read(MANIFEST)["decisions_sha256"] != file_hash(DECISIONS):
        raise ValueError("different deployment catalog")
    with DECISIONS.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    allowed = (
        {("H100", s) for s in DESIGN["scenario_seeds"]}
        | set(PAIRS)
        | {(DEVICE, s) for s in SEEDS}
    )
    tasks = load_tasks("test")
    if len(rows) != len(allowed) * len(tasks):
        raise ValueError("missing task")
    lookup = {(r["profile"], int(r["seed"]), r["task"]): r for r in rows}
    if set(lookup) != {(d, s, t.id) for d, s in allowed for t in tasks}:
        raise ValueError("wrong profiles or task split")
    return lookup, sorted(allowed), tasks


def run(out):
    lookup, pairs, tasks = checked()
    cal = load_panel(SOURCE)["calibration"]
    table_rows = []
    with registered(), register():
        for profile, seed in pairs:
            model = Scenario(profile, seed, cal)
            for t in tasks:
                r = lookup[profile, seed, t.id]
                selected = r["selected"]
                if r["gpu_action"] != "keep" or (selected == "incumbent") != (
                    r["admitted"] == "False"
                ):
                    raise ValueError("wrong deployment")
                old = min(model.time(t, k) for k in ("compiled", "vendor"))
                times = {
                    s: model.time(t, s) for s in SCHEDULES if not model.invalid(t, s)
                }
                fastest = min(times, key=times.get) if times else None
                oracle = old / times[fastest] if fastest else 0.0
                deployed = 1.0 if selected == "incumbent" else old / times[selected]
                if deployed > max(1.0, oracle):
                    raise ValueError("better than the oracle")
                table_rows.append(
                    {
                        "profile": profile,
                        "seed": seed,
                        "task": t.id,
                        "op": t.op,
                        "category": t.category,
                        "exposure": t.split,
                        "valid": len(times),
                        "incumbent_us": old,
                        "best_code": fastest,
                        "best_ratio": oracle,
                        "selected": selected,
                        "selected_ratio": deployed,
                        "opportunity": oracle >= DESIGN["minimum_ratio"],
                        "admitted": selected != "incumbent",
                        "close_to_optimum": deployed >= max(1, oracle) * 0.99,
                    }
                )
    out.mkdir(exist_ok=True, parents=True)
    table(out / "headroom.csv", table_rows)
    groups = {}
    for key in ("op", "profile", "category", "exposure"):
        for k in sorted({r[key] for r in table_rows}):
            b = [r for r in table_rows if r[key] == k]
            groups[k] = {
                "n": len(b),
                "admitted": sum(r["admitted"] for r in b),
                "missed": sum(r["opportunity"] and not r["admitted"] for r in b),
                "admitted_below_margin": sum(
                    not r["opportunity"] and r["admitted"] for r in b
                ),
                "opportunities": {
                    str(z): sum(z * r["best_ratio"] >= 1.03 for r in b)
                    for z in (0.85, 1.0, 1.15)
                },
                "oracle": st.geometric_mean(max(1, r["best_ratio"]) for r in b),
                "selected": st.geometric_mean(r["selected_ratio"] for r in b),
                "possible_codes": dict(
                    Counter(r["best_code"] for r in b if r["opportunity"])
                ),
            }
    summary = {
        "scope": "post hoc latent opportunity, no search purchases or deployment",
        "profiles": len(pairs),
        "task_instances": len(table_rows),
        "program_pairs": len(table_rows) * len(SCHEDULES),
        "unavailable": sum(len(SCHEDULES) - r["valid"] for r in table_rows),
        "groups": groups,
    }
    save(out / "headroom.json", summary)
    for t in ("compute", "memory", "fused"):
        print(t, groups[t])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
