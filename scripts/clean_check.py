"""Audit the second clean-checkout campaign from raw records with no network."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.checks import equivalent
from atlas.core import ROOT, file_hash, read, save
from atlas.metrics import numeric
from scripts import host_intervals, verify
from tiles import digits
from tiles import verify as tiles

HERE = ROOT / "traces/clean-rebuild"
DIGITS = ROOT / "traces/digits"
REVISION = "6536ce7b0776290bdc792dcebeda3c6d76a6b367"


def checkout(record, short=False):
    clean, head = ("clean", "revision") if short else ("clean_checkout", "git_head")
    if record[clean] is not True or record[head] != REVISION:
        raise ValueError("inconsistent checkout")


def tiles_check(full):
    first = ROOT / "traces/tiles"
    again = HERE / "tiles"
    assembly = read(again / "assembly.json")
    for field in ("compiler", "flags", "llc"):
        equivalent(assembly[field], read(first / "assembly.json")[field])
    checks = read(again / "checks.json")
    equivalent(checks, read(first / "checks.json"))
    for name in (
        "gemm-flat.ptx",
        "gemm-tile.ptx",
        "distance-flat.ptx",
        "distance-tile.ptx",
    ):
        equivalent(file_hash(first / name), checks["ptx"][name])
    if full:
        equivalent(tiles.functional(first), checks)
    raw = read(again / "host.json")
    report = tiles.host_report(raw)
    equivalent(report, read(again / "host-results.json"))
    times = [assembly["build_s"]]
    for block, original in zip(
        raw["builds"], read(first / "host.json")["builds"], strict=True
    ):
        times.extend([block["build"]["build_s"], block["elapsed_s"]])
        for k in ("flags", "file", "registry"):
            equivalent(block["build"][k], original["build"][k])
    if not all(numeric(t) and t > 0 for t in times):
        raise ValueError("missing transfer time")
    return {
        "instrumented": report["audit_cases"],
        "paired_ptx": len(checks["cases"]),
        "checked_binary_hashes": len(checks["ptx"]),
        "gpu_action": report["hardware_action"],
    }


def check(full=False):
    record = verify.selection()
    a, b = verify.archived()
    record["stored"] = {"transfer": a, "graph": b}
    single = read(HERE / "transfer/raw.json")
    graph = read(HERE / "graph/raw.json")
    data = read(DIGITS / "raw.json")
    checkout(single)
    checkout(graph)
    checkout(data, True)
    t, g = verify.paybacks(single, graph, HERE / "transfer/transfer.ptx")
    record["fresh"] = {"transfer": t, "graph": g}
    equivalent(record, read(HERE / "report.json"))
    for phase, payload in record["fresh"].items():
        equivalent(payload, read(HERE / phase / "payback.json"))
    ci = host_intervals.summarize_rounds(graph)
    equivalent(ci, read(HERE / "graph/intervals.json"))
    nn = digits.report(data)
    equivalent(nn, read(DIGITS / "payback.json"))
    pilot = read(DIGITS / "pilot/raw.json")
    equivalent(digits.report(pilot), read(DIGITS / "pilot/payback.json"))
    equivalent(data["identity"], pilot["identity"])
    if pilot["clean"] is not False:
        raise ValueError("pilot must remain separate")
    registers = tiles_check(full)
    if any(r["gpu_action"] != "keep" for r in (t, g, nn, registers)):
        raise ValueError("unauthorized deployment")
    return {
        "revision": REVISION,
        "scope": "host timing and functional checks only",
        "application": g["cpu_payback"],
        "graph_block5_ratio": ci["sensitivity"][1]["intervals"]["ratio"],
        "standalone": t["host_payback"],
        "digits": nn["host_payback"],
        "digits_block5_ratio": nn["paired_block_interval"],
        "digit_queries": nn["queries"],
        "checked_distances": nn["checked_distances"],
        "tiles": registers,
        "code": t["code"],
        "ptx": record["ptx_cases"],
        "modeled_application": g["simulated_target_payback"],
        "gpu_action": "keep",
        "verified_gpu_savings": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--full", action="store_true", help="also execute all paired PTX cases"
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = check(args.full)
    if args.out:
        save(args.out, result)
    print(result)
