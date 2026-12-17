"""Verify the primary decision and recompute both application bills without network access.

The default command replays the stored CPU observations and a selected standalone
PTX entry. --fresh builds and times the host transfer and four-stage graph again.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel
from atlas.checks import equivalent, inspect_phase, verify_grid, verify_rebuilds
from atlas.core import ROOT, file_hash, read, save
from atlas.experiment import flatten, point
from atlas.freeze import verify
from atlas.metrics import joint
from scripts import application, transfer
from scripts.export import plan
from scripts.targets import ARCHES, BLACKWELL, EXPORTED, inspect


def verify_kernel(row):
    if row["gpu_action"] != "keep" or not row["source"]:
        raise ValueError("wrong intended destination")
    path = EXPORTED / row["source"]
    if file_hash(path) != row["sha256"] or file_hash(transfer.FILE) != row["sha256"]:
        raise ValueError("the example is not the selected program")
    tested = {}
    for arch in (*ARCHES, *BLACKWELL):
        folder = ROOT / "traces/targets" / arch
        case = load_panel(folder / (path.stem + ".json.gz"))
        binary = folder / (path.stem + ".ptx.gz")
        raw = gzip.decompress(binary.read_bytes())
        from hashlib import sha256

        if (
            case["build"]["source"] != row["sha256"]
            or case["build"]["ptx"] != sha256(raw).hexdigest()
        ):
            raise ValueError("wrong assembly or source identity")
        symbols = {"atlas_generated": (row["task"]["op"], row["simulated_selection"])}
        measured = inspect(raw.decode(), arch, symbols, case["seed"])
        equivalent(measured, case["checks"])
        tested[arch] = len(measured["atlas_generated"]["cases"])
    return tested


def selection():
    lock = verify()
    if verify_grid() != 1260:
        raise ValueError("incomplete sanitizer checks")
    cohort = inspect_phase("test")
    directory = ROOT / "traces/rebuilds"
    results = read(ROOT / "results/test/scenario.json")
    equivalent(verify_rebuilds(cohort, directory), results["checkpoint_rebuilds"])
    equivalent(lock["root"], results["freeze"])
    selected = []
    for endpoint, role in (("primary", "primary"), ("comparison", "reference")):
        spec = lock[endpoint]
        run = next(t for t in cohort if t["policy"] == spec["policy"])
        cap = spec["checkpoint"]
        row = point(run, cap)
        equivalent(row, {k: results[role][k] for k in row})
        equivalent(flatten(run, cap), results[role + "_rows"])
        selected.append(row)
    primary, ref = selected
    winner = next(t for t in cohort if t["policy"] == primary["policy"])
    cap = primary["checkpoint"]
    proof = load_panel(directory / f"checkpoint-{cap}.json.gz")
    programs, choices = plan(winner, primary, proof, cap)
    stored = read(EXPORTED / "manifest.json")
    equivalent(choices, stored["choices"])
    if (
        stored["activation_authority"] is not False
        or stored["hardware_action"] != "keep"
        or stored["protocol"] != lock["root"]
        or stored["programs"] != len(programs)
        or stored["simulated_admissions"] != primary["accepted"]
        or stored["suite_tasks"] != len(choices)
        or stored["ptx_sha256"] != file_hash(directory / f"checkpoint-{cap}.ptx")
    ):
        raise ValueError("manifest changed")
    for filename, source in programs.items():
        equivalent((EXPORTED / filename).read_text(), source)
    row = next(v for v in choices if v["task"]["id"] == transfer.TASK.id)
    checks = verify_kernel(row)
    return dict(
        freeze=lock["root"],
        kernel=row,
        ptx_cases=checks,
        primary=primary,
        reference=ref,
        point_criterion=joint(primary, ref),
        scope="controlled simulation and host replay",
        hardware_action="keep",
    )


def paybacks(transfer_raw, app_raw, ptx):
    chosen = transfer.summarize(transfer_raw, ptx_path=ptx)
    graph = application.summarize(app_raw)
    if chosen["gpu_action"] != "keep" or graph["gpu_action"] != "keep":
        raise ValueError("hardware activation is outside the experiment")
    equivalent(chosen["modeled_application"]["target"], graph["simulated_target_payback"])
    equivalent(
        chosen["modeled_application"], read(ROOT / "results/test/scenario.json")["application"]
    )
    return chosen, graph


def archived():
    t = ROOT / "traces/clean"
    a = ROOT / "traces/application"
    original, graph = paybacks(read(t / "raw.json"), read(a / "raw.json"), t / "transfer.ptx")
    equivalent(original, read(t / "payback.json"))
    equivalent(graph, read(a / "payback.json"))
    return original, graph


def fresh(folder, llc):
    for stage in ("transfer", "graph"):
        if (folder / stage / "raw.json").exists():
            raise ValueError("use a new folder for a separate timing trial")
    chosen = transfer.run(folder / "transfer", llc)
    save(folder / "transfer/raw.json", chosen)
    graph = application.run(folder / "graph")
    save(folder / "graph/raw.json", graph)
    confirmed, app = paybacks(chosen, graph, folder / "transfer/ir/kernels.ptx" if llc else None)
    save(folder / "transfer/payback.json", confirmed)
    save(folder / "graph/payback.json", app)
    return confirmed, app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--llc", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "scratch/verified")
    args = p.parse_args()
    if args.llc and not args.fresh:
        p.error("use --fresh with --llc")
    report = selection()
    row = report["kernel"]
    print("Transfer", row["task"]["id"], row["simulated_selection"], row["sha256"], flush=True)
    print("Functional PTX cases", report["ptx_cases"], flush=True)
    t, a = archived()
    report["stored"] = dict(transfer=t, graph=a)
    if args.fresh:
        t, a = fresh(args.out.resolve(), args.llc)
        report["fresh"] = dict(transfer=t, graph=a)
    save(args.out / "report.json", report)
    print("Host payback in calls", a["cpu_payback"]["calls"])
    print("Modeled target cost recovered in", a["simulated_target_payback"]["calls"], "calls")
    print("GPU action", report["hardware_action"])


if __name__ == "__main__":
    main()
