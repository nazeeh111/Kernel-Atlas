"""Checkpointed study driver and separate accounting for the preparation of the archive."""

from __future__ import annotations

import math
from pathlib import Path

from .archive import PROFILES, load_panel, store_panel
from .core import OPS, ROOT, digest, file_hash
from .metrics import dominates, suite
from .search import CAPS, calibrate, get_prior, run_family
from .simulator import DESIGN, Scenario, load_tasks, source_labels

SOURCE_POLICIES = (
    "forced",
    "specs",
    "fixed",
    "atlas",
    "atlas_no_model",
    "atlas_full",
    "atlas_sparse",
)
SOURCE = ROOT / "traces/source.json.gz"


def code_identity():
    include = sorted((ROOT / "atlas").glob("*.py")) + sorted((ROOT / "kernels").glob("*.*"))
    include += sorted(p for p in (ROOT / "protocols").glob("*.json") if p.name != "freeze.json")
    include += [SOURCE]
    return digest({str(p.relative_to(ROOT)): file_hash(p) for p in include})


def source_cost(source):
    # Baseline setup billed on each distinct source task and device too.
    seen = set()
    cost = 0.0
    for row in source["rows"]:
        cost += row["gpu_seconds"]
        key = row["device"], row["task"]
        if key not in seen:
            sc = Scenario(row["device"], DESIGN["seed"], source["calibration"])
            task = next(t for t in load_tasks("source") if t.id == row["task"])
            cost += sum(sc.compile_seconds(task, b, "setup") for b in ("vendor", "compiled"))
            seen.add(key)
    return cost


def run_epoch(device, mode, engine, folder, seed=None, *, resume=True):
    """Atomic family checkpoints. Model queries are checkpointed separately."""
    if mode not in DESIGN["comparators"]:
        raise ValueError("unknown comparison")
    source = load_panel(SOURCE)
    sources = source_labels(source)
    if seed is None:
        seed = DESIGN["target_seed"] if device == PROFILES["target_scenario"] else DESIGN["seed"]
    sc = Scenario(device, seed, source["calibration"])
    prior = get_prior(sources, sc.device, mode)
    probes, probe_events = calibrate(sc, prior, mode)
    tasks = load_tasks("test")
    identity = code_identity()
    records = []
    for op in OPS:
        path = Path(folder) / f"{device}-{seed}" / mode / (op + ".json.gz")
        key = digest([identity, device, mode, seed, op, probe_events])
        if resume and path.is_file():
            stored = load_panel(path)
            if key != stored["key"] or digest(stored["data"]) != stored["hash"]:
                raise ValueError("stale checkpoint, use a new run directory: " + str(path))
            result = stored["data"]
        else:
            result = run_family(
                sc, mode, [t for t in tasks if t.op == op], prior, probes, engine, seed
            )
            store_panel(path, dict(key=key, data=result, hash=digest(result)))
        records.append(result)
    return dict(
        kind="simulation",
        device=device,
        seed=seed,
        policy=mode,
        source_s=source_cost(source) if mode in SOURCE_POLICIES else 0.0,
        probes=probe_events,
        families=records,
    )


def flatten(run, cap):
    return [r for block in run["families"] for r in block["reports"] if r["checkpoint"] == cap]


def point(run, cap):
    rows = flatten(run, cap)
    if [r["task"] for r in rows] != [t.id for t in load_tasks("test")]:
        raise ValueError("suite identity mismatch")
    calls = [c for block in run["families"] for c in block["requests"] if c["checkpoint"] <= cap]
    for family in run["families"]:
        rounds = [c["checkpoint"] for c in family["requests"]]
        if run["policy"] in ("portfolio", "evolution"):
            valid = rounds == CAPS
        elif run["policy"] == "minimal":
            valid = rounds == CAPS[:1]
        elif run["policy"] in ("atlas", "atlas_full"):
            novel = all(r["split"] == "novel" for r in family["reports"])
            active = any(r["attempts"] for r in family["reports"])
            # Full search may override a first-step discard without buying a model call.
            needed = (
                novel
                and active
                and (
                    run["policy"] == "atlas"
                    or any(
                        h["reason"] == "model tie-break on a novel family"
                        for t in family["tasks"]
                        for h in t["history"]
                    )
                )
            )
            valid = rounds == (CAPS[:1] if needed else [])
        else:
            valid = rounds == []
        if not valid or any(
            type(c["tokens"]) is not int or c["tokens"] <= 0 for c in family["requests"]
        ):
            raise ValueError("incomplete or invalid inference meter")
    # Diagnostic replay time is not counted as fresh inference. The logical cost
    # is the full measured cost of every proposal, even if its receipt was cached.
    if len({c["key"] for c in calls}) != len(calls):
        raise ValueError("ambiguous duplicated model receipt")
    tokens = sum(c["tokens"] for c in calls)
    probes = sum(event["gpu_seconds"] for event in run["probes"])
    cost = sum(r["gpu_seconds"] for r in rows) + probes
    failed = sum(r["failures"] for r in rows) + sum(e["failed"] for e in run["probes"])
    attempts = sum(r["attempts"] for r in rows) + len(run["probes"])
    token_limit = DESIGN["simulation"]["token_caps_per_family"][CAPS.index(cap)] * len(OPS)
    gpu_limit = DESIGN["simulation"]["gpu_seconds_per_task_caps"][CAPS.index(cap)] * len(rows)
    if cost > gpu_limit or tokens > token_limit:
        raise ValueError("joint budget exceeded")
    first_token = sum(c["tokens"] for c in run["families"][0]["requests"] if c["checkpoint"] <= cap)
    # Cold-start cost for a single task is a conservative allocation of the
    # family-wide prompts and every cross-task probe. It is not an isolated rerun.
    first = rows[0]["gpu_seconds"] + probes
    return dict(
        policy=run["policy"],
        checkpoint=cap,
        **suite(rows, len(rows)),
        gpu_seconds=cost,
        modeled_gpu_hours=cost / 3600,
        cold_modeled_gpu_hours=(cost + run["source_s"]) / 3600,
        ten_uses_modeled_gpu_hours=(cost + run["source_s"] / 10) / 3600,
        hundred_uses_modeled_gpu_hours=(cost + run["source_s"] / 100) / 3600,
        tokens=tokens,
        source_seconds=run["source_s"],
        cold_first_seconds=first + run["source_s"],
        first_tokens=first_token,
        marginal_first_seconds=first,
        probe_seconds=probes,
        failed=failed,
        attempts=attempts,
        model_calls=len(calls),
        inference_wall_s=sum(c["elapsed_s"] for c in calls),
        per_task_s=cost / len(rows),
        per_task_tokens=tokens / len(rows),
        total_gpu_limit_s=gpu_limit,
        total_token_limit=token_limit,
        with_archive_s={
            str(n): cost + run["source_s"] / n
            for n in DESIGN["simulation"]["source_reuse_horizons"]
        },
    )


def operating_points(runs):
    points = [point(run, c) for run in runs for c in CAPS]
    for p in points:
        p["pareto"] = not any(dominates(q, p) for q in points)
    return points


def select_reference(points):
    candidates = DESIGN["reference_candidates"]
    full = [p for p in points if p["policy"] in candidates and p["checkpoint"] == CAPS[-1]]
    if sorted(p["policy"] for p in full) != sorted(candidates):
        raise ValueError("incomplete validation point set")
    return max(
        full,
        key=lambda p: (
            math.log(p["speed"]) + p["coverage"],
            p["speed"],
            -p["gpu_seconds"],
            p["policy"],
        ),
    )["policy"]


def install_run(run, folder, engine):
    base = Path(folder)
    store_panel(base / (run["policy"] + ".json.gz"), run)
    for family in run["families"]:
        for c in family["requests"]:
            src = engine.folder / (c["key"] + ".json")
            from .core import atomic

            atomic(base / "receipts" / src.name, src.read_bytes())
