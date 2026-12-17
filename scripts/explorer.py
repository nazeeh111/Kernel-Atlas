"""Build a portable, offline HTML reader from checked numeric reports and raw decisions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.analysis import application
from atlas.archive import load_panel
from atlas.checks import equivalent, validate_accounting
from atlas.core import ROOT, atomic, read
from atlas.experiment import SOURCE, flatten
from atlas.freeze import verify
from atlas.metrics import suite
from atlas.simulator import DESIGN, Scenario
from challenge.runs import stats

DISPLAY = {
    "atlas": "Kernel Atlas",
    "allocation": "Pooled search",
    "budgeted": "Budgeted search",
    "evolution": "Evolution",
    "minimal": "Minimal prompt",
    "portfolio": "Portfolio",
    "kt_mls": "Kernel Tuner MLS",
    "oe_database": "OpenEvolve adapter",
    "scratch": "Random scratch",
    "gp": "Scratch GP",
    "autotune": "Ordered grid",
    "forced": "Forced reuse",
    "specs": "Descriptors only",
    "fixed": "Fixed probes",
    "atlas_full": "Without stopping",
    "atlas_no_model": "Without language model",
    "atlas_sparse": "Without model or layout check",
}
FAMILY = {
    "gemm": "Matrix product",
    "distance": "Squared distance",
    "axpby": "Weighted sum",
    "transpose": "Transpose",
    "bias_relu": "Bias + ReLU",
    "silu_gate": "SiLU gate",
}


def series(label, source, profile, folder, primary, wrapped=False, *, seed=None):
    records = []
    runs = {}
    for p in source:
        key = p["policy"]
        cap = p["checkpoint"]
        if key not in runs:
            base = (
                ROOT / "traces/supplement"
                if folder == ROOT / "traces/test" and key in ("kt_mls", "oe_database")
                else folder
            )
            data = load_panel(base / (key + ".json.gz"))
            run = data["run"] if wrapped else data
            validate_accounting(run)
            if (
                run["policy"] != key
                or run["seed"] != seed
                or (wrapped and int(folder.name) != run["seed"])
            ):
                raise ValueError("wrong evidence")
            runs[key] = run
        run = runs[key]
        rows = flatten(run, cap)
        check = stats(run, cap)
        totals = suite(rows, 24)
        for k in ("speed", "coverage", "accepted"):
            equivalent(totals[k], p[k])
        for k in ("gpu_seconds", "tokens", "source_seconds", "attempts", "failed"):
            equivalent(check[k], p[k])
        records.append(
            dict(
                id=f"{key}-{cap}",
                policy=key,
                cap=cap,
                speed=p["speed"],
                accepted=p["accepted"],
                worker=p["gpu_seconds"],
                tokens=p["tokens"],
                setup=p["source_seconds"],
                attempts=p["attempts"],
                failed=p["failed"],
                ready=check["marginal_first_seconds"],
                rows=[
                    [
                        r[k]
                        for k in (
                            "op",
                            "task",
                            "winner",
                            "speed",
                            "attempts",
                            "failures",
                            "stopped",
                        )
                    ]
                    for r in rows
                ],
            )
        )
    if len({r["id"] for r in records}) != len(records) or len(records) != 3 * len(runs):
        raise ValueError("incomplete frontier")
    choices = [
        r
        for r in records
        if r["cap"] == 16 and r["policy"] in ("evolution", "minimal", "portfolio", "oe_database")
    ]
    fastest = max(choices, key=lambda r: (r["speed"], r["accepted"], -r["worker"]))
    return dict(
        label=label,
        primary=primary,
        points=records,
        app=profile["application"],
        seed=seed,
        fastest=fastest["id"],
    )


def repetitions():
    folder = ROOT / "results/adaptive"
    seeds = DESIGN["scenario_seeds"]
    report = read(folder / "adaptive.json")
    checks = read(folder / "checks.json")
    equivalent([r["seed"] for r in report["seeds"]], seeds)
    equivalent(checks["additional_seeds"], seeds[1:])
    if len(checks["checkpoints"]) != 3:
        raise ValueError("missing proof for repeated searches")
    groups = {seed: [] for seed in seeds}
    with (folder / "points.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            row = dict(policy=record["policy"])
            for k in ("checkpoint", "accepted", "tokens", "attempts", "failed"):
                row[k] = int(record[k])
            for k in ("speed", "coverage", "gpu_seconds", "source_seconds"):
                row[k] = float(record[k])
            groups[int(record["seed"])].append(row)
    required = {(k, c) for k in DESIGN["comparators"] for c in DESIGN["checkpoints"]}
    calibration = load_panel(SOURCE)["calibration"]
    for index, seed in enumerate(seeds[1:], 1):
        if {(r["policy"], r["checkpoint"]) for r in groups[seed]} != required:
            raise ValueError("incomplete repeat")
        folder = ROOT / "traces/adaptive" / str(seed)
        main = load_panel(folder / "atlas.json.gz")
        app = application(main, Scenario("H100", seed, calibration), 8)
        yield series(
            f"H100 · repeat {index}",
            groups[seed],
            dict(application=app),
            folder,
            "atlas-8",
            seed=seed,
        )


def study_forecasts(simulation, archive):
    base = read(ROOT / "results/replication/report.json")
    audit = read(ROOT / "results/replication/readback.json")
    equivalent(audit["criterion"], base["criterion_met"])
    data = {"H100 simulation": simulation["forecast"], "W7800 replay": archive["forecast"]}
    for condition in ("familiar", "withheld"):
        sample = {
            x["method"]: x
            for x in base["groups"]
            if x["family"] == "all" and x["condition"] == condition
        }
        comp = next(
            q
            for q in base["comparisons"]
            if q["condition"] == condition and q["control"] == "specs"
        )
        equivalent(sample["greedy"]["mae"] - sample["specs"]["mae"], comp["estimate"])
        data["2080 Ti · " + condition] = dict(
            source=sample["source"],
            specs=sample["specs"],
            probes=sample["greedy"],
            probes_minus_specs=dict(delta=comp["estimate"], ci=comp["interval"]),
        )
    return data


def terminal():
    group = read(ROOT / "results/challenge/study.json")
    if not group["replayed"] or len(group["episodes"]) != 8 or not group["rebuilds"]:
        raise ValueError("unverified terminal study")
    counters = {}
    for episode in group["episodes"]:
        d = episode["device"]
        counters[d] = counters.get(d, 0) + 1
        label = {"B200": "B200", "RTXPRO6000SE": "RTX PRO 6000"}[d]
        yield series(
            f"{label} · draw {counters[d]}",
            episode["points"],
            episode,
            ROOT / "traces/challenge" / d / str(episode["seed"]),
            "budgeted-16",
            True,
            seed=episode["seed"],
        )


def pack(core=False):
    primary = read(ROOT / "results/test/scenario.json")
    equivalent(primary["freeze"], verify()["root"])
    panel = read(ROOT / "results/test/archive.json")
    raw = load_panel(ROOT / "traces/replay/W7800.json.gz")
    conv = raw["episodes"]["convolution"]
    short, full = [next(r for r in conv["runs"] if r["mode"] == m) for m in ("atlas", "atlas_full")]
    apps = read(ROOT / "traces/application/payback.json")
    records = [
        series(
            "H100 · primary",
            [*primary["all_points"], *read(ROOT / "results/supplement/points.json")["points"]],
            primary,
            ROOT / "traces/test",
            "atlas-8",
            seed=DESIGN["target_seed"],
        )
    ]
    if not core:
        second = read(ROOT / "results/ada/study.json")
        if not second["verified_decisions"]:
            raise ValueError("unreplayed follow-up")
        for i, episode in enumerate(second["episodes"], 1):
            records.append(
                series(
                    f"RTX 4090 · draw {i}",
                    episode["points"],
                    episode,
                    ROOT / "traces/ada" / str(episode["seed"]),
                    "allocation-8",
                    True,
                    seed=episode["seed"],
                )
            )
        records.extend(terminal())
        records.extend(repetitions())
    return dict(
        policies=DISPLAY,
        families=FAMILY,
        studies=records,
        evidence=dict(
            cpu=apps["pooled"],
            forecast=study_forecasts(primary, panel),
            replay=dict(
                policy=short["results"][1],
                continuation=full["results"][1],
                trials=full["trials"][:10],
                reference_ms=conv["incumbent_score_ms"],
            ),
            paired=primary["paired"],
        ),
    )


def build(out, core=False):
    folder = ROOT / "explorer"
    raw = json.dumps(pack(core), separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    doc = (folder / "index.html").read_text()
    for name in ("ui.css", "logic.js", "screen.js", "DATA"):
        marker = "<!--" + name + "-->"
        if doc.count(marker) != 1:
            raise ValueError("invalid input " + name)
        doc = doc.replace(marker, raw if name == "DATA" else (folder / name).read_text())
    atomic(out, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--core", action="store_true", help="include the primary study only")
    a = p.parse_args()
    build(a.out, a.core)
