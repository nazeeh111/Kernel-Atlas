"""Regenerate one simulation and verify the host and PTX evidence in the small bundle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.checks import equivalent
from atlas.core import ROOT, digest, read
from crossed import optimizer, rebuild
from stability import rebuild as base


def verify(campaign, folder):
    meta, choices = optimizer.replay(campaign)
    saved = read(folder / "checks.json")
    matches = [r for r in choices if r["checkpoint"] == 16 and r["task"] == saved["task"]]
    if len(matches) != 1 or not matches[0]["source"]:
        raise ValueError("expected one admitted simulation task with a source file")
    row = matches[0]
    lock = digest([meta, row])
    complete, bill = base.audit_journal(
        read(folder / "starts.json"), lock, ["sanitize-16", "ir-16"]
    )
    checked = [
        rebuild.check_stage(
            lock,
            16,
            stage,
            [(row["task"], row["simulated_selection"])],
            folder,
            complete[stage + "-16"],
            full=True,
        )
        for stage in base.STAGES
    ]
    current = dict(
        lock=lock,
        task=row["task"],
        gpu_action="keep",
        source=row["source"],
        sha256=row["source_sha256"],
        tests=checked,
        charges=bill,
        scope="host sanitizers, CUDA IR and interpreted PTX",
    )
    equivalent(saved, current)
    return current


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, default=ROOT / "example")
    p.add_argument("--proof", type=Path, default=ROOT / "example-proof")
    args = p.parse_args()
    proof = verify(args.campaign, args.proof)
    print("Replayed all three search checkpoints and checked", proof["source"])
    print(
        "Verified",
        sum(x["cases"] for x in proof["tests"]),
        "host and adapted-IR receipts and reinterpreted",
        sum(x["ptx_cases"] for x in proof["tests"]),
        "PTX cases",
    )
    print("Physical decision is keep")
