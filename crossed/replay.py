"""Regenerate complete simulation trajectories using only published model receipts.

The solver sees the original measured prefixes and the descriptor, never
the stored winners. A replay creates no model requests to a provider.
"""

from __future__ import annotations

import argparse
import platform
import tempfile
import time
from pathlib import Path

from atlas.checks import equivalent
from atlas.core import ROOT, digest, file_hash, read, save
from atlas.experiment import flatten, run_epoch
from atlas.model import Model
from challenge import runs
from followup.experiment import registered
from scripts import controls
from scripts.strategies import activate

from . import frame as f
from .collect import scenario
from .evidence import episode

PUBLIC = ROOT / "results/replayed-search.json"


def clean(run):
    if run["kind"] == "supplemental simulation":
        if run["binding"] != file_hash(controls.LOCK):
            raise ValueError("unbound supplementary trajectory")
        run = {k: v for k, v in run.items() if k != "binding"}
        run["kind"] = "simulation"
    return run


def regenerate(cell, folder, work):
    p, s, m = cell
    engine = Model(folder / "receipts")
    if m == "budgeted":
        return runs.budgeted(scenario(*cell), runs.chosen())
    if m == "allocation":
        return runs.allocate(scenario(*cell), runs.previous())
    if m in runs.METHODS:
        return runs.external(scenario(*cell), m, engine)
    return run_epoch(f.locate(*cell)[2], m, engine, work, seed=s, resume=False)


def discrete(run):
    """A small difference in a quantity must never change a rank, charge, or decision."""
    result = []
    for cap in f.CAPS:
        point = runs.stats(run, cap)
        item = {
            k: point[k]
            for k in (
                "speed",
                "accepted",
                "attempts",
                "failed",
                "gpu_seconds",
                "tokens",
                "model_calls",
            )
        }
        item["decisions"] = [
            (q["task"], q["offered"], q["winner"], q["speed"], q["accepted"])
            for q in flatten(run, cap)
        ]
        result.append(item)
    return digest(result)


def identity(cell, root, saved):
    p, s, m = cell
    parent, path, dev = f.locate(*cell)
    keys = runs.checked(saved, dev, s, m, parent / "receipts")
    key = digest([[q, file_hash(parent / "receipts" / (q + ".json"))] for q in sorted(keys)])
    return dict(
        profile=p,
        seed=s,
        policy=m,
        trace=file_hash(path),
        receipts=key,
        decisions=discrete(saved),
        logical_requests=len(keys),
    )


def run_one(cell, root):
    folder, _, _ = f.locate(*cell)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        clone = regenerate(cell, folder, Path(tmp))
    # Read the reference only after the search has proposed every candidate.
    stored = clean(episode(cell, root))
    equivalent(stored, clone)
    row = identity(cell, root, stored)
    if row["decisions"] != discrete(clone):
        raise ValueError("different quality, cost or nomination")
    return row


def ordered():
    return [*f.cells(additions=False), *f.cells(additions=True)]


def begin(folder, root):
    metadata = dict(
        lock=root,
        engine=file_hash(Path(__file__)),
        python=platform.python_version(),
        modules=file_hash(ROOT / "supplements/modules.json"),
        numpy="2.3.5",
        new_model_calls=0,
        scope="offline regeneration with recorded answers",
        gpu_action="keep",
    )
    path = folder / "environment.json"
    if not path.exists():
        if list(folder.glob("*.json")):
            raise ValueError("missing campaign identity")
        save(path, metadata)
    if read(path) != metadata:
        raise ValueError("different replay inputs or interpreter")
    return metadata


def replay(folder, modules, *, parent_only=False, output=None):
    import fcntl

    if parent_only and output:
        raise ValueError("a partial campaign cannot issue a release record")
    root = f.check()
    activate(modules)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "writer.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = begin(folder, root)
        results = []
        with registered(), runs.register():
            for i, cell in enumerate(ordered()):
                if parent_only and f.missing(*cell):
                    break
                path = folder / f"run-{i:03d}.json"
                if path.exists():
                    record = read(path)
                    original = clean(episode(cell, root))
                    if (
                        record["result"] != identity(cell, root, original)
                        or record["engine"] != metadata["engine"]
                    ):
                        raise ValueError("stale replay receipt")
                else:
                    start = time.monotonic()
                    result = run_one(cell, root)
                    record = dict(
                        result=result, engine=metadata["engine"], elapsed_s=time.monotonic() - start
                    )
                    save(path, record)
                    print(i + 1, *cell, "checked", flush=True)
                results.append(record["result"])
        if len(results) != (342 if parent_only else 391):
            raise ValueError("partial replay")
        if output:
            if output.exists():
                raise FileExistsError("choose a new output")
            save(
                output,
                dict(
                    metadata,
                    episodes=results,
                    requests=sum(r["logical_requests"] for r in results),
                    checkpoints=3 * len(results),
                ),
            )
    return results


def verify(path=PUBLIC):
    root = f.check()
    obj = read(path)
    if (
        obj["engine"] != file_hash(Path(__file__))
        or obj["lock"] != root
        or obj["modules"] != file_hash(ROOT / "supplements/modules.json")
        or obj["numpy"] != "2.3.5"
        or obj["new_model_calls"] != 0
        or obj["gpu_action"] != "keep"
        or obj["checkpoints"] != 1173
        or len(obj["episodes"]) != 391
    ):
        raise ValueError("replay receipt changed")
    for r, cell in zip(obj["episodes"], ordered(), strict=True):
        trial = clean(episode(cell, root))
        if r != identity(cell, root, trial):
            raise ValueError("replay receipt and raw decisions differ")
    if sum(r["logical_requests"] for r in obj["episodes"]) != obj["requests"]:
        raise ValueError("invalid logical call count")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--work", type=Path, help="a persistent private directory for per-episode checkpoints"
    )
    p.add_argument("--modules", type=Path)
    p.add_argument("--out", type=Path, help="new receipt recording all 391 replays")
    p.add_argument("--parent-only", action="store_true")
    args = p.parse_args()
    if args.work or args.modules or args.out or args.parent_only:
        if not (args.work and args.modules):
            p.error("supply --work and the pinned --modules to regenerate")
        results = replay(args.work, args.modules, parent_only=args.parent_only, output=args.out)
        print(len(results), "trajectories replayed without new inference")
    else:
        print(
            verify()["checkpoints"],
            "checkpoint identities checked against the retained search receipts",
        )
