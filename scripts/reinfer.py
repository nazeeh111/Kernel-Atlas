"""Rerun the four prompted searches with a fresh local engine or replay that audit.

The task split, proposal policy, reference points, program validity, simulator
disturbances and price schedule stay fixed. The model calls are new. The
optimizer receives no original answer or score. The comparison is post hoc.
"""

from __future__ import annotations

import argparse
import copy
import math
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import PROFILES, load_panel
from atlas.checks import equivalent, receipt_check, validate_accounting
from atlas.core import ROOT, digest, file_hash, read, save
from atlas.experiment import point, run_epoch
from atlas.freeze import verify
from atlas.model import QWEN, Model
from atlas.search import CAPS
from atlas.simulator import DESIGN
from challenge.journal import LoggedModel, reconcile

POLICIES = ("atlas", "minimal", "evolution", "portfolio")
STAGES = (
    ("development", PROFILES["validation"], DESIGN["seed"]),
    ("test", PROFILES["target_scenario"], DESIGN["target_seed"]),
)
DEFAULT = ROOT / "traces/inference-check"


def setup():
    return {
        "protocol": verify()["root"],
        "policies": list(POLICIES),
        "stages": [list(row) for row in STAGES],
        "model": QWEN,
        "engine": "llama.cpp b13407 CPU",
        "journal": file_hash(ROOT / "challenge/journal.py"),
        "scope": "independent model rerun of existing simulation draws",
    }


def normalized(trial):
    """Only the measured CPU inference times may differ."""
    x = copy.deepcopy(trial)
    for family in x["families"]:
        for event in family["requests"]:
            del event["elapsed_s"]
    return x


def compare_paths(run, stage, folder):
    receipt_check(run, folder / "receipts")
    validate_accounting(run)
    mode = run["policy"]
    reference = ROOT / "traces" / stage
    old = load_panel(reference / (mode + ".json.gz"))
    receipt_check(old, reference / "receipts")
    validate_accounting(old)
    new = normalized(run)
    prev = normalized(old)
    try:
        equivalent(new, prev)
        same = True
    except ValueError:
        same = False
    original = {q["key"]: q for f in prev["families"] for q in f["requests"]}
    current = {q["key"]: q for f in new["families"] for q in f["requests"]}
    common = sorted(original.keys() & current.keys())
    counters = 0
    equal_answers = 0
    for key in common:
        file = "receipts/" + key + ".json"
        before = read(reference / file)
        after = read(folder / file)
        equal_answers += before["answer"] == after["answer"]
        counters += before["usage"] == after["usage"]
    points = []
    for cap in CAPS:
        a = point(run, cap)
        b = point(old, cap)
        diff = {
            k: [b[k], v] for k, v in a.items() if k != "inference_wall_s" and b[k] != v
        }
        points.append(
            {
                "checkpoint": cap,
                "speed": a["speed"],
                "accepted": a["accepted"],
                "tokens": a["tokens"],
                "modeled_worker_s": a["gpu_seconds"],
                "differences": diff,
            }
        )
    return {
        "stage": stage,
        "policy": mode,
        "same_path": same,
        "current_queries": len(current),
        "previous_queries": len(original),
        "common": len(common),
        "same_answers": equal_answers,
        "same_usage": counters,
        "points": points,
        "calls": point(run, CAPS[-1])["model_calls"],
    }


def check(folder):
    cfg = read(folder / "config.json")
    equivalent(setup(), cfg["study"])
    if not re.fullmatch("[0-9a-f]{64}", cfg["executable"]):
        raise ValueError("invalid binary digest")
    receipts = folder / "receipts"
    engine = Model(receipts)
    summaries = []
    expected = []
    for stage, device, seed in STAGES:
        for policy in POLICIES:
            run = rebuild(device, policy, engine, seed)
            summaries.append(compare_paths(run, stage, folder))
            expected.extend(
                (device, seed, policy, q["key"])
                for f in run["families"]
                for q in f["requests"]
            )
    report = reconcile(read(folder / "journal.json"), digest(cfg), receipts, expected)
    logical = sum(r["points"][-1]["tokens"] for r in summaries)
    workers = math.fsum(r["points"][-1]["modeled_worker_s"] for r in summaries)
    uniform = all(
        r["same_path"]
        and r["same_answers"]
        == r["same_usage"]
        == r["common"]
        == r["calls"]
        == r["previous_queries"]
        and not any(p["differences"] for p in r["points"])
        for r in summaries
    )
    return {
        "scope": cfg["study"]["scope"],
        "campaigns": summaries,
        "all_matched": uniform,
        "calls": len(expected),
        "tokens": logical,
        "worker_s_if_charged_again": workers,
        "allocation_gpu_hours": None,
        "journal": report,
        "gpu_action": "keep",
    }


def rebuild(device, policy, engine, seed):
    import tempfile

    work = ROOT / "scratch"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as tmp:
        return run_epoch(device, policy, engine, Path(tmp), seed, resume=False)


def execute(folder, exe, weights, resume):
    import fcntl

    # Only run the pinned offline CPU engine. Keep external paths out of receipts.
    version = subprocess.run(
        [str(exe), "--version"], timeout=60, check=True, text=True, capture_output=True
    )
    if "build 13407, commit 26c4f74c7" not in version.stdout + version.stderr:
        raise ValueError("different engine")
    cfg = {"study": setup(), "executable": file_hash(exe)}
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / "config.json"
        if resume:
            equivalent(read(path), cfg)
            if (folder / "completed.json").exists():
                raise ValueError("already completed, use offline replay")
            event = (
                read(folder / "journal.json")["events"]
                if (folder / "journal.json").exists()
                else []
            )
            if event:
                print(
                    "Last observed start",
                    event[-1]["index"],
                    event[-1]["outcome"],
                    flush=True,
                )
        else:
            if any(f.name != ".writer" for f in folder.iterdir()):
                raise ValueError("use an empty folder or inspect before --resume")
            save(path, cfg)
        engine = LoggedModel(
            folder / "receipts", exe, weights, folder / "journal.json", digest(cfg)
        )
        for stage, device, seed in STAGES:
            for policy in POLICIES:
                print("Running", stage, device, policy, flush=True)
                engine.context = (device, seed, policy)
                run = run_epoch(device, policy, engine, folder / "checkpoints", seed)
                row = compare_paths(run, stage, folder)
                save(folder / "interim" / (stage + "-" + policy + ".json"), row)
                print(
                    "Matched",
                    row["same_answers"],
                    "of",
                    row["calls"],
                    "calls. Path agreement",
                    row["same_path"],
                    flush=True,
                )
        save(folder / "completed.json", check(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.executable or args.weights or args.resume:
        if (
            not args.executable
            or not args.weights
            or args.folder.resolve() == DEFAULT.resolve()
        ):
            parser.error(
                "fresh measurement requires both local files and a separate --folder"
            )
        execute(args.folder, args.executable, args.weights, args.resume)
        report = read(args.folder / "completed.json")
    else:
        report = check(args.folder)
    if args.out:
        save(args.out, report)
    print(
        "Matched",
        report["all_matched"],
        "logical calls",
        report["calls"],
        "tokens",
        report["tokens"],
    )
    print(report["journal"])
