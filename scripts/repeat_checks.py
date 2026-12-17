"""Rebuild the union of all distinct offers at each adaptive repetition checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent, rebuild_jobs, verify_rebuilds
from atlas.core import ROOT, atomic, digest, file_hash, save
from atlas.freeze import verify
from atlas.ir import confirm
from atlas.search import CAPS
from atlas.simulator import DESIGN
from scripts.ptx import inspect
from scripts.repeats import LOCK, SEEDS, SUBSET, run_for, verify_inputs


def collect(folder):
    # The primary seed was compiled independently under traces/rebuilds.
    runs, hashes = [], {}
    for seed in SEEDS[1:]:
        for mode in SUBSET["all"]:
            data, _ = run_for(folder, mode, seed)
            runs.append(data)
            hashes[f"{seed}/{mode}"] = digest(data)
    return runs, digest([file_hash(LOCK), hashes])


def build(runs, work, folder, llc):
    parent = verify()["root"]
    for cap in CAPS:
        pairs, extra = rebuild_jobs(runs, cap)
        path = folder / f"checkpoint-{cap}.json.gz"
        if path.exists():
            print("Validating existing checkpoint", cap, flush=True)
            continue
        destination = work / f"checkpoint-{cap}"
        seed = DESIGN["host_test_seed"] + cap * 100
        expected = digest([parent, "test", cap, pairs, [(t.id, k, s) for t, k, s, _, _ in extra]])
        proof = confirm(pairs, seed, destination, extra, llc)
        ptx = (destination / "kernels.ptx").read_text()
        proof["assembly"] = inspect(ptx, pairs, seed + 9000)
        atomic(folder / f"checkpoint-{cap}.ptx", ptx)
        store_panel(path, dict(request=expected, pairs=pairs, proof=proof, digest=digest(proof)))
        print(cap, len(pairs), "schedules", len(extra), "unique full-size cases", flush=True)


def evaluate(traces, work, llc=None, full=False):
    verify_inputs()
    runs, identity = collect(traces)
    directory = traces / "rebuilds"
    if llc:
        build(runs, work, directory, llc)
    counts = verify_rebuilds(runs, directory)
    for cap, row in zip(CAPS, counts, strict=True):
        evidence = load_panel(directory / f"checkpoint-{cap}.json.gz")
        proof = evidence["proof"]
        if proof["assembly"]["sha256"] != proof["build"]["ptx"]:
            raise ValueError("PTX identity mismatch")
        if full:
            ptx = (directory / f"checkpoint-{cap}.ptx").read_text()
            equivalent(inspect(ptx, evidence["pairs"], proof["seed"] + 9000), proof["assembly"])
        row["assembly_cases"] = sum(
            len(item["cases"]) for item in proof["assembly"]["entries"].values()
        )
        if row["assembly_cases"] != 4 * row["schedules"]:
            raise ValueError("bad assembly coverage")
    return dict(traces=identity, additional_seeds=list(SEEDS[1:]), checkpoints=counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=ROOT / "traces/adaptive")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--llc", type=Path, help="Rebuild if missing")
    p.add_argument("--full", action="store_true", help="Repeat every assembly case")
    args = p.parse_args()
    result = evaluate(args.traces, args.work, args.llc, args.full)
    save(args.out, result)
    print(result["checkpoints"])
