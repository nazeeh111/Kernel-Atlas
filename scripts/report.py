"""Rebuild the statistical tables and the payback calculation from raw traces."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.analysis import analyze_archive, analyze_scenario
from atlas.archive import PROFILES, load_panel, store_panel
from atlas.checks import (
    equivalent,
    inspect_phase,
    verify_grid,
    verify_panels,
    verify_rebuilds,
)
from atlas.core import ROOT, read, save
from atlas.experiment import SOURCE
from atlas.freeze import verify
from atlas.host import summarize
from atlas.ledger import ledger
from atlas.replay import replay, replay_summary
from atlas.simulator import DESIGN, calibration, make_source
from scripts.ptx import inspect as inspect_ptx


def table(path, data):
    with path.open("w", newline="") as f:
        fields = [k for k, v in data[0].items() if not isinstance(v, (dict, list))]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def analyze(phase, out, full, work):
    test = phase == "test"
    lock = verify() if test else None
    checks = verify_grid()
    count = verify_panels(test)
    equivalent(make_source(calibration()), load_panel(SOURCE))
    print(checks, "sanitized cases and", count, "input panels checked", flush=True)
    runs = inspect_phase(phase, full=full, work=work)
    proof = verify_rebuilds(runs, ROOT / "traces/rebuilds") if test else []
    if test:
        for cap in DESIGN["checkpoints"]:
            folder = ROOT / "traces/rebuilds"
            item = load_panel(folder / f"checkpoint-{cap}.json.gz")
            evidence = item["proof"]
            if "ptx" in evidence["build"]:
                text = (folder / f"checkpoint-{cap}.ptx").read_text()
                if evidence["assembly"]["sha256"] != evidence["build"]["ptx"]:
                    raise ValueError("assembly binding changed")
                if full:
                    equivalent(
                        inspect_ptx(text, item["pairs"], evidence["seed"] + 9000),
                        evidence["assembly"],
                    )
    reference = read(ROOT / "traces/development/reference.json")
    result, forecast = analyze_scenario(runs, reference, stress=test)
    result.update(
        freeze=lock["root"] if test else None, host_checks=checks, checkpoint_rebuilds=proof
    )
    name = PROFILES["target_replay" if test else "validation"]
    trace = load_panel(ROOT / f"traces/replay/{name}.json.gz")
    if trace["device"] != name:
        raise ValueError("wrong replay device")
    if full:
        print("Re-executing the counterfactual archive search", flush=True)
        equivalent(replay(name), trace)
    # The compressed JSON sorts mapping keys. Restore the declared list order
    # before the strict family-by-family comparison. No values are modified.
    from atlas.archive import FAMILIES
    if set(trace["episodes"]) != set(FAMILIES):
        raise ValueError("missing or extra archive family")
    trace["episodes"] = {key: trace["episodes"][key] for key in FAMILIES}
    equivalent(replay_summary(trace), read(ROOT / f"traces/replay/{name}-points.json"))
    archival = analyze_archive(trace)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "scenario.json", result)
    store_panel(out / "prediction.json.gz", forecast)
    save(out / "archive.json", archival)
    table(
        out / "ledger.csv",
        [e for run in runs for e in ledger(run, ROOT / "traces" / phase / "receipts")],
    )
    table(out / "points.csv", result["all_points"])
    table(out / "archive.csv", archival["points"])
    table(out / "decisions.csv", result["primary_rows"])
    table(out / "harm.csv", result["harm"]["rows"])
    table(out / "stopping.csv", result["stopping"]["rows"])
    if test:
        table(
            out / "sensitivity.csv",
            [
                dict(
                    seed=d["seed"],
                    incumbent_time_factor=d["incumbent_time_factor"],
                    atlas_speed=d["atlas"]["speed"],
                    reference_speed=d["reference"]["speed"],
                    atlas_coverage=d["atlas"]["coverage"],
                    reference_coverage=d["reference"]["coverage"],
                )
                for d in result["stress"]
            ],
        )
    save(out / "host-payback.json", summarize(read(ROOT / "traces/host-first.json")))
    print("Reference", reference, flush=True)
    for name in ("primary", "reference"):
        row = result[name]
        print(
            row["policy"],
            row["checkpoint"],
            row["speed"],
            row["accepted"],
            row["gpu_seconds"],
            row["tokens"],
        )
    print("Joint outcome", result["criteria"])
    for summary in [result, archival]:
        print(summary["target"], "probe MAE difference", summary["forecast"]["probes_minus_specs"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("test", "development"), default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--full", action="store_true", help="repeat search with checked model receipts")
    p.add_argument("--work", type=Path, default=ROOT / "scratch/replication")
    a = p.parse_args()
    analyze(a.phase, a.out, a.full, a.work)
