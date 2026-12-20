"""Fill just the missing cells. A replay never loads weights or writes study data."""

from __future__ import annotations

import argparse
from pathlib import Path

from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import ROOT, atomic, digest, read
from atlas.experiment import SOURCE
from atlas.model import Model
from atlas.simulator import Scenario
from challenge import runs
from challenge.journal import LoggedModel, reconcile
from followup.experiment import registered
from scripts.strategies import activate

from . import frame as f

JOURNAL = f.TRACES / "inference.json"
RECEIPTS = f.TRACES / "receipts"


def scenario(profile, seed, mode):
    _, _, device = f.locate(profile, seed, mode)
    return Scenario(device, seed, load_panel(SOURCE)["calibration"])


def execute(profile, seed, mode, model):
    if not f.missing(profile, seed, mode):
        raise ValueError("trajectory already exists in the parent")
    sc = scenario(profile, seed, mode)
    if mode == f.CANDIDATE:
        return runs.budgeted(sc, runs.chosen())
    if mode == "allocation":
        return runs.allocate(sc, runs.previous())
    if mode in ("kt_mls", "oe_database"):
        return runs.external(sc, mode, model)
    raise ValueError("unexpected new trajectory")


def order():
    # Commit non-model cells first, then start a single journaled model worker.
    return sorted(f.cells(additions=True), key=lambda cell: cell[2] == "oe_database")


def persist(result, folder, keys, root, path):
    for key in sorted(keys):
        dest = RECEIPTS / (key + ".json")
        raw = (folder / dest.name).read_bytes()
        if dest.exists():
            if dest.read_bytes() != raw:
                raise ValueError("existing receipt differs")
        else:
            atomic(dest, raw)
    if not path.exists():
        store_panel(path, dict(lock=root, digest=digest(result), run=result))
    equivalent(runs.read_episode(path, root), result)


def public_inventory():
    expected = {f.locate(*cell)[1] for cell in order()}
    if set(f.TRACES.glob("*/*/*.json.gz")) != expected:
        raise ValueError("missing or unregistered trajectory")


def metered(bill):
    return not any(bill[k] for k in ("failed_or_interrupted", "missing_runtime", "token_reserve"))


def verify(root, *, regenerate=False):
    public_inventory()
    engine = Model(RECEIPTS)
    requests = []
    for cell in order():
        profile, seed, mode = cell
        _, path, device = f.locate(*cell)
        saved = runs.read_episode(path, root)
        runs.checked(saved, device, seed, mode, RECEIPTS)
        requests.extend(
            (device, seed, mode, q["key"]) for fam in saved["families"] for q in fam["requests"]
        )
        if regenerate:
            other = execute(*cell, engine)
            equivalent(saved, other)
            for cap in f.CAPS:
                a, b = runs.stats(saved, cap), runs.stats(other, cap)
                equivalent(a, b)
                if any(
                    a[k] != b[k]
                    for k in ("accepted", "tokens", "attempts", "failed", "speed", "gpu_seconds")
                ):
                    raise ValueError("replay changed a decision coordinate")
            print(profile, seed, mode, "replayed", flush=True)
    if len(requests) != 198:
        raise ValueError("incomplete model audit")
    return reconcile(read(JOURNAL), root, RECEIPTS, requests)


def collect(args, root):
    import fcntl

    if args.meter.resolve().is_relative_to(f.TRACES.resolve()):
        raise ValueError("keep the working meter outside the release")
    if f.git("status", "--porcelain", "--", "crossed/lock.json") or not f.git(
        "ls-files", "--", "crossed/lock.json"
    ):
        raise ValueError("commit the design lock first")
    args.meter.mkdir(exist_ok=True, parents=True)
    with (args.meter / "writer.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = LoggedModel(args.meter, args.llama, args.gguf, JOURNAL, root)
        for index, cell in enumerate(order(), 1):
            _, seed, mode = cell
            _, path, device = f.locate(*cell)
            model.context = device, seed, mode
            if path.exists():
                saved = runs.read_episode(path, root)
            else:
                saved = execute(*cell, model)
            keys = runs.checked(saved, device, seed, mode, model.folder)
            persist(saved, model.folder, keys, root, path)
            print(index, device, seed, mode, len(keys), "calls", flush=True)
        return verify(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("collect", "replay", "check"))
    p.add_argument("--modules", type=Path)
    p.add_argument("--llama", type=Path)
    p.add_argument("--gguf", type=Path)
    p.add_argument("--meter", type=Path, default=ROOT / "scratch/cross-meter")
    args = p.parse_args()
    if args.operation == "collect" and not (args.llama and args.gguf):
        p.error("collection requires both --llama and --gguf")
    if args.operation != "check" and not args.modules:
        p.error("--modules required for search and regeneration")
    root = f.check()
    if args.operation != "check":
        activate(args.modules)
    with registered():
        bill = (
            collect(args, root)
            if args.operation == "collect"
            else verify(root, regenerate=args.operation == "replay")
        )
    print(bill, flush=True)
