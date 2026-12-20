"""Run the frozen, budgeted transfer policy on a supplied device description.

No GPU observation or model starts here. Only the descriptor, source archive
and callbacks for purchased simulated measurements are visible to the policy.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.archive import DEVICES, load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import SCHEDULES, atomic, digest, emit, file_hash, read, save
from atlas.experiment import SOURCE, flatten
from atlas.simulator import Scenario
from challenge import runs, seal
from scripts.batch import hardware
from scripts.import_panel import unique
from scripts.report import table
from stability import rebuild as base

from . import readback, rebuild
from .frame import CAPS

STANDARD = dict(name="H100", vendor="NVIDIA", bandwidth=3350, fp32=67, wave=32)
EXAMPLE = "bias_relu-512x1024x1-s1"


def parse(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def descriptor(raw):
    if type(raw) is not dict or set(raw) != set(STANDARD):
        raise ValueError("provide name, vendor, bandwidth, fp32 and wave")
    d = hardware(raw)
    if not d.name.isprintable() or not d.vendor.isprintable():
        raise ValueError("nonprintable device label")
    if d.name in DEVICES and d != DEVICES[d.name]:
        raise ValueError("use a distinct name for different specifications")
    return d


def scenario(spec, seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("use a nonnegative integer scenario seed")
    d = descriptor(spec)
    calibration = load_panel(SOURCE)["calibration"]
    # Scenario takes an archive name. Restrict registration to construction
    # and never mutate a known descriptor.
    if d.name in DEVICES:
        sc = Scenario(d.name, seed, calibration)
    else:
        DEVICES[d.name] = d
        try:
            sc = Scenario(d.name, seed, calibration)
        finally:
            del DEVICES[d.name]
    return sc


def simulate(spec, seed):
    return runs.budgeted(scenario(spec, seed), runs.chosen())


def material(run, spec, seed, lock):
    if (
        run["device"] != descriptor(spec).name
        or run["seed"] != seed
        or run["policy"] != "budgeted"
        or run["kind"] != "simulation"
    ):
        raise ValueError("simulation identity changed")
    runs.verify_budget(run)
    prices = readback.price(run, None)
    kernels = {}
    snapshots = []
    levels = {}
    all_tasks = {t["task"]: t for fam in run["families"] for t in fam["tasks"]}
    for c in CAPS:
        v = runs.stats(run, c)
        rows = flatten(run, c)
        v["offers"] = sum(r["offered"] is not None for r in rows)
        readback.check(prices[c], v)
        if v["model_calls"] or v["tokens"]:
            raise ValueError("the fixed policy makes no model requests")
        events = [h for t in all_tasks.values() for h in t["history"] if h["round"] <= c]
        v["actions"] = dict(Counter(e["action"] for e in events))
        v["fallbacks"] = len(rows) - v["accepted"]
        levels[str(c)] = v
        for row in rows:
            t = all_tasks[row["task"]]
            history = [e for e in t["history"] if e["round"] <= c]
            chosen = row["winner"]
            decision = dict(
                checkpoint=c,
                task=row["task"],
                op=row["op"],
                split=row["split"],
                category=row["category"],
                first_action=history[0]["action"],
                retunes=sum(e["action"] == "retune" for e in history),
                attempts=len(history),
                failures=row["failures"],
                offered=row["offered"],
                simulated_selection=chosen,
                simulated_speed=row["speed"],
                source=None,
                source_sha256=None,
                block_x=None,
                grid_x=None,
                gpu_action="keep",
            )
            if row["accepted"]:
                name = row["op"] + "_" + chosen + ".cu"
                code = emit(row["op"], chosen)
                kernels[name] = code
                schedule = SCHEDULES[chosen]
                n = rebuild.base.TASKS[row["task"]]
                tile = schedule.block * schedule.width
                decision.update(
                    source=name,
                    source_sha256=sha256(code.encode()).hexdigest(),
                    block_x=schedule.block,
                    grid_x=(n.rows * n.cols + tile - 1) // tile,
                )
            snapshots.append(decision)
    summary = dict(
        scope="simulation of a 24-task batch",
        gpu_action="keep",
        policy="budgeted",
        search_lock=lock,
        descriptor=spec,
        seed=seed,
        plan=asdict(runs.chosen()),
        trajectory_sha256=digest(run),
        checkpoints=levels,
        device_time_measured=False,
        source_kind="simulated",
        physical_allocation_hours=None,
    )
    return summary, snapshots, kernels


def generate(spec, seed, destination):
    if destination.exists():
        raise FileExistsError("choose a new directory or use --verify")
    lock = seal.check()["root"]
    run = simulate(spec, seed)
    result, choices, files = material(run, spec, seed, lock)
    # Preserve prior runs. A manifest is written only after every other output.
    destination.mkdir(parents=True, exist_ok=False)
    store_panel(destination / "trace.json.gz", run)
    table(destination / "decisions.csv", choices)
    for name, source in files.items():
        atomic(destination / "kernels" / name, source)
    save(destination / "summary.json", result)
    return result, choices


def replay(folder):
    original = parse(folder / "summary.json")
    spec = original["descriptor"]
    seed = original["seed"]
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dst = Path(tmp) / "replay"
        summary, choices = generate(spec, seed, dst)
        if original != summary:
            raise ValueError("changed summary")
        raw = load_panel(folder / "trace.json.gz")
        equivalent(raw, load_panel(dst / "trace.json.gz"))
        if digest(raw) != summary["trajectory_sha256"]:
            raise ValueError("trace digest mismatch")

        def inventory(root):
            return {
                p.relative_to(root): file_hash(p)
                for p in root.rglob("*")
                if p.is_file() and p != root / "trace.json.gz"
            }

        if inventory(dst) != inventory(folder):
            raise ValueError("decision or source changed")
    return summary, choices


def check_choice(summary, choices, task, folder, llc):
    """Test the final selected source on the host. Report a fallback as-is."""
    match = [q for q in choices if q["checkpoint"] == 16 and q["task"] == task]
    if len(match) != 1:
        raise ValueError("choose one of the 24 exact task IDs in decisions.csv")
    row = match[0]
    if folder.exists():
        raise FileExistsError("use a new proof directory")
    if not row["source"]:
        result = dict(task=task, gpu_action="keep", reason="no simulated admission", tests=[])
        save(folder / "checks.json", result)
        return result
    if not llc or not llc.is_file():
        raise ValueError("a functional PTX check requires a path to LLVM llc")
    folder.mkdir(parents=True, exist_ok=False)
    tag = digest([summary, row])
    jobs = [(task, row["simulated_selection"])]
    journal = dict(lock=tag, events=[])
    index = folder / "starts.json"
    save(index, journal)
    tests = []
    with TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as work:
        for stage in base.STAGES:
            fn = partial(rebuild.compile_stage, Path(work), folder, llc, tag, 16, stage, jobs)
            base.append_attempt(journal, index, stage + "-16", fn)
            checked = rebuild.check_stage(
                tag,
                16,
                stage,
                jobs,
                folder,
                journal["events"][-1],
                full=True,
                work=Path(work),
                llc=llc,
            )
            tests.append(checked)
    _, bill = base.audit_journal(read(index), tag, [s + "-16" for s in base.STAGES])
    result = dict(
        lock=tag,
        task=task,
        gpu_action="keep",
        source=row["source"],
        sha256=row["source_sha256"],
        tests=tests,
        charges=bill,
        scope="host sanitizers, CUDA IR and interpreted PTX",
    )
    save(folder / "checks.json", result)
    return result
