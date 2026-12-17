"""Export all preregistered transfer decisions, including unchanged tasks.

The index links each selected translation unit to the simulation record, its two
confirmation blocks, and the independent full-shape functional check. This is an
offline collection of programs and observations, never a live certificate.
"""

from __future__ import annotations

import argparse
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel
from atlas.checks import (
    equivalent,
    receipt_check,
    validate_accounting,
    verify_cases,
    verify_grid,
)
from atlas.core import ROOT, atomic, digest, file_hash, save
from atlas.experiment import flatten, point
from atlas.freeze import verify
from atlas.host import hidden
from atlas.ir import unit
from atlas.metrics import compare
from atlas.simulator import DESIGN, load_tasks
from challenge.runs import MODE, PAIRS
from challenge.seal import check as final_check
from followup.experiment import DEVICE, SEEDS
from followup.experiment import check as second_check
from scripts.export import selected
from scripts.ptx import inspect
from scripts.repeats import verify_inputs
from scripts.report import table

TRACES = ROOT / "traces"
TASKS = {t.id: t for t in load_tasks("test")}
PHASES = ("test", "adaptive", "ada", "challenge")


def positions(phase):
    if phase == "test":
        yield TRACES / phase / "atlas.json.gz", "H100", DESIGN["target_seed"], "atlas", 8, None
    elif phase == "adaptive":
        verify_inputs()
        for s in DESIGN["scenario_seeds"][1:]:
            yield TRACES / phase / str(s) / "atlas.json.gz", "H100", s, "atlas", 8, None
    elif phase == "ada":
        lock = second_check()["root"]
        for s in SEEDS:
            yield TRACES / phase / str(s) / "allocation.json.gz", DEVICE, s, "allocation", 8, lock
    elif phase == "challenge":
        lock = final_check()["root"]
        for d, s in PAIRS:
            yield TRACES / phase / d / str(s) / f"{MODE}.json.gz", d, s, MODE, 16, lock
    else:
        raise ValueError("unknown study")


def checkpoint(phase, cap, full=False):
    parent = TRACES if phase == "test" else TRACES / phase
    base = parent / "rebuilds"
    path = base / f"checkpoint-{cap}.json.gz"
    bundle = load_panel(path)
    proof = bundle["proof"]
    ptx = base / f"checkpoint-{cap}.ptx"
    pairs = [tuple(p) for p in bundle["pairs"]]
    seed = (
        dict(
            test=DESIGN["host_test_seed"],
            adaptive=DESIGN["host_test_seed"],
            ada=126701,
            challenge=317501,
        )[phase]
        + cap * 100
    )
    if not (
        bundle["digest"] == digest(proof)
        and proof["backend"] == "host-adapted CUDA IR"
        and proof["seed"] == seed
        and proof["build"]["unit"] == sha256(unit(pairs).encode()).hexdigest()
        and proof["assembly"]["sha256"] == proof["build"]["ptx"] == file_hash(ptx)
        and proof["build"]["sdk_shim"] == file_hash(ROOT / "kernels/frontend.h")
    ):
        raise ValueError("checkpoint identity mismatch")
    if full:
        equivalent(inspect(ptx.read_text(), pairs, seed + 9000), proof["assembly"])
    jobs = list(hidden(pairs, seed))
    extra = proof["cases"][len(jobs) :]
    ids = [(r["task"], r["code"]) for r in extra]
    if sorted(set(ids)) != ids:
        raise ValueError("duplicate or unordered full-size observations")
    jobs.extend((TASKS[k], c, seed + 1000 + i, 0, 0) for i, (k, c) in enumerate(ids))
    verify_cases(proof["cases"], jobs)
    return path, bundle


def proof_rows(run, choices, cap):
    reports = flatten(run, cap)
    trials = {t["task"]: t for f in run["families"] for t in f["tasks"]}
    if set(trials) != set(TASKS):
        raise ValueError("task cohort changed")
    for r, entry in zip(reports, choices, strict=True):
        task = entry["task"]["id"]
        if r["task"] != task:
            raise ValueError("task order changed")
        trace = trials[task]
        gates = [g for g in trace["confirmations"] if g["checkpoint"] == cap]
        if len(gates) != int(bool(r["offered"])):
            raise ValueError("missing gate")
        if r["offered"]:
            options = [
                e
                for e in trace["history"]
                if e["round"] <= cap and e["code"] == r["offered"] and not e["failed"]
            ]
            if len(options) != 1 or gates[0]["code"] != options[0]["code"]:
                raise ValueError("offer is not a unique measured program")
        if r["accepted"]:
            if len(gates[0]["checks"]) != 2 or not gates[0]["accepted"]:
                raise ValueError("unverified acceptance")
            equity = DESIGN["familywise_alpha_per_task_policy"] / (2 * len(DESIGN["checkpoints"]))
            bounds = []
            for block in gates[0]["checks"]:
                rec = compare(
                    block["timing_us"],
                    margin=DESIGN["minimum_ratio"],
                    alpha=equity,
                    require_vendor=True,
                )
                if not rec["passes"]:
                    raise ValueError("failed timing gate")
                bounds.extend(x["lower"] for x in rec["comparisons"].values())
            lower = min(bounds)
        else:
            lower = None
        yield dict(
            task=task,
            op=r["op"],
            split=r["split"],
            category=r["category"],
            offered=r["offered"],
            selected=entry["simulated_selection"],
            admitted=r["accepted"],
            speed=entry["simulated_speed"],
            min_confirmation_bound=lower,
            source=entry["source"],
            source_sha256=entry.get("sha256"),
            dispatch=entry.get("dispatch_id"),
            ir_seed=entry.get("ir_seed"),
            block_x=entry.get("block_x"),
            grid_x=entry.get("grid_x"),
            gpu_action="keep",
            verification_digest=digest(gates) if gates else None,
        )


def build(out, phases=PHASES, full=False):
    verify()
    verify_grid()
    files = {}
    rows = []
    index = []
    for phase in phases:
        path = proof = None
        for source, device, seed, mode, cap, root in positions(phase):
            data = load_panel(source)
            if root is not None:
                if data["lock"] != root or data["digest"] != digest(data["run"]):
                    raise ValueError("changed search episode")
                data = data["run"]
            if (data["device"], data["seed"], data["policy"]) != (device, seed, mode):
                raise ValueError("wrong operator or episode")
            receipt_check(data, TRACES / phase / "receipts")
            validate_accounting(data)
            pt = point(data, cap)
            if proof is None:
                path, proof = checkpoint(phase, cap, full)
            programs, records = selected(data, pt, proof, cap)
            for name, text in programs.items():
                if files.setdefault(name, text) != text:
                    raise ValueError("non-unique program ID")
            evidence = dict(study=phase, profile=device, seed=seed, policy=mode, cap=cap)
            rows.extend(dict(**evidence, **r) for r in proof_rows(data, records, cap))
            index.append(
                dict(
                    **evidence,
                    raw=source.relative_to(ROOT).as_posix(),
                    trace_sha256=file_hash(source),
                    checkpoint=path.relative_to(ROOT).as_posix(),
                    proof_sha256=file_hash(path),
                    speed=pt["speed"],
                    admitted=pt["accepted"],
                    tasks=pt["count"],
                )
            )
        print(phase, len(index), "cumulative draws checked", flush=True)
    if not rows or len(rows) != len(TASKS) * len(index):
        raise ValueError("missing decisions")
    out.mkdir(exist_ok=True, parents=True)
    if any(p.name not in files for p in out.glob("*.cu")):
        raise ValueError("use an empty directory or the same cohort")
    for name, body in files.items():
        path = out / name
        if path.exists() and path.read_text() != body:
            raise ValueError("existing program differs")
        atomic(path, body)
    table(out / "decisions.csv", rows)
    meta = dict(
        scope="simulated selections only",
        activation_authority=False,
        gpu_action="keep",
        draws=len(index),
        episodes=index,
        choices=len(rows),
        programs=len(files),
        admissions=sum(r["admitted"] for r in rows),
        files={k: file_hash(out / k) for k in files},
        decisions_sha256=file_hash(out / "decisions.csv"),
    )
    save(out / "manifest.json", meta)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="+", choices=PHASES, default=PHASES)
    p.add_argument("--full", action="store_true", help="also execute archived checkpoint PTX")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(set(a.only)) != len(a.only):
        p.error("repeated cohort")
    result = build(a.out, a.only, a.full)
    print(result["programs"], "distinct programs across", result["choices"], "task instances")
