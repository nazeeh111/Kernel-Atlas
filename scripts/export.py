"""Materialize exactly the admitted schedules as independent CUDA translation units."""

from __future__ import annotations

import argparse
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel
from atlas.checks import equivalent, inspect_phase, verify_grid, verify_rebuilds
from atlas.core import ROOT, SCHEDULES, atomic, emit, file_hash, read, save
from atlas.experiment import flatten, point
from atlas.freeze import verify
from atlas.ir import identifier
from atlas.simulator import load_tasks
from scripts.ptx import inspect


def plan(run, report, record, cap):
    if run["kind"] != "simulation" or run["policy"] != "atlas" or report["checkpoint"] != cap:
        raise ValueError("unexpected release point")
    return selected(run, report, record, cap)


def selected(run, report, record, cap):
    """Bind selected entries of a registered simulation to a checkpoint proof."""
    if run["kind"] != "simulation" or (run["policy"], cap) not in (
        ("atlas", 8),
        ("allocation", 8),
        ("budgeted", 16),
    ):
        raise ValueError("unregistered transfer policy or cap")
    calculated = point(run, cap)
    equivalent(calculated, {k: report[k] for k in calculated})
    proof = record["proof"]
    evidence = {(c["task"], c["code"]): c for c in proof["cases"]}
    files, choices = {}, []
    for task, row in zip(load_tasks("test"), flatten(run, cap), strict=True):
        if task.id != row["task"]:
            raise ValueError("shape or layout changed")
        action = dict(
            task=task.record(),
            gpu_action="keep",
            simulated_speed=row["speed"],
            simulated_selection=row["winner"],
            source=None,
        )
        code = row["winner"]
        if row["accepted"]:
            if code != row["offered"] or code not in SCHEDULES:
                raise ValueError("winner was never offered")
            artifact = emit(task.op, code)
            name = f"{task.op}_{code}.cu"
            c = evidence[(task.id, code)]
            fingerprint = sha256(artifact.encode()).hexdigest()
            if fingerprint != c["candidate_sha256"] or c["cells"] != task.rows * task.cols:
                raise ValueError("source and verification evidence disagree")
            tests = proof["assembly"]["entries"][identifier(task.op, code)]["cases"]
            if len(tests) != 4:
                raise ValueError("incomplete bounded assembly check")
            files[name] = artifact
            s = SCHEDULES[code]
            extent = s.block * s.width
            action.update(
                source=name,
                sha256=fingerprint,
                block_x=s.block,
                grid_x=(task.rows * task.cols + extent - 1) // extent,
                dispatch_id=c["dispatch"],
                ir_seed=c["seed"],
                max_error_over_bound=c["error_over_bound"],
            )
        elif code != "incumbent" or row["speed"] != 1.0:
            raise ValueError("fallback cannot have an activation or gain")
        choices.append(action)
    if sum(x["source"] is not None for x in choices) != report["accepted"]:
        raise ValueError("wrong admission count")
    return files, choices


def generate(out, work, replay=False):
    lock = verify()
    verify_grid()
    runs = inspect_phase("test", full=replay, work=work)
    directory = ROOT / "traces/rebuilds"
    verify_rebuilds(runs, directory)
    point_spec = lock["primary"]
    cap = point_spec["checkpoint"]
    primary = next(r for r in runs if r["policy"] == point_spec["policy"])
    item = load_panel(directory / f"checkpoint-{cap}.json.gz")
    proof = item["proof"]
    assembly = directory / f"checkpoint-{cap}.ptx"
    if file_hash(assembly) != proof["assembly"]["sha256"]:
        raise ValueError("unbound PTX")
    if replay:
        equivalent(
            inspect(assembly.read_text(), item["pairs"], proof["seed"] + 9000), proof["assembly"]
        )
    report = read(ROOT / "results/test/scenario.json")
    equivalent(flatten(primary, cap), report["primary_rows"])
    files, choices = plan(primary, report["primary"], item, cap)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name not in files for p in out.glob("*.cu")):
        raise ValueError("reuse an empty directory for a new cohort")
    for name, text in sorted(files.items()):
        dest = out / name
        if dest.exists() and dest.read_text() != text:
            raise ValueError("refusing to overwrite a different kernel")
        atomic(dest, text)
    save(
        out / "manifest.json",
        dict(
            endpoint="H100 simulation with independent host and compiler checks",
            hardware_action="keep",
            activation_authority=False,
            protocol=lock["root"],
            checkpoint=cap,
            programs=len(files),
            simulated_admissions=report["primary"]["accepted"],
            suite_tasks=len(choices),
            entry="atlas_generated",
            abi="x, y, z, rows, cols, inner, stride",
            ptx_sha256=file_hash(assembly),
            choices=choices,
        ),
    )
    print(
        len(files), "translation units for", report["primary"]["accepted"], "simulated admissions"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, default=ROOT / "scratch/export-check")
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    generate(args.out, args.work, args.full)
