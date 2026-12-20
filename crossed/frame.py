"""Bind every old episode, receipt and decision rule before filling any gap."""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter

from atlas.core import ROOT, digest, file_hash, read, save
from challenge import runs, seal
from scripts import recount, repeats
from stability import inputs

HERE = ROOT / "crossed"
LOCK = HERE / "lock.json"
TRACES = ROOT / "traces/crossed"
OUT = ROOT / "results/crossed"
PARENT = "c056cfe0bb75429d9c2bfb9c7f3d552b00121f29"
PROFILES = ("H100", "RTX 4090", "B200", "RTX PRO 6000")
DRAWS = tuple(inputs.expected())
MODES = tuple(runs.MODES)
CAPS = (4, 8, 16)
AGENTS = ("minimal", "portfolio", "evolution", "oe_database")
EXTENDED = AGENTS + ("scratch", "gp", "autotune", "kt_mls")
CANDIDATE = "budgeted"
REPS = 10000
SEED = 97241


def missing(profile, seed, mode):
    if (profile, seed) not in DRAWS or mode not in MODES:
        raise ValueError("unknown comparison cell")
    if profile == "H100":
        return mode in ("allocation", CANDIDATE) or (
            seed != recount.CONFIG["target_seed"] and mode in recount.SUPPLEMENT
        )
    return profile == "RTX 4090" and mode == CANDIDATE


def cells(*, additions=None):
    for p, seed in DRAWS:
        for mode in MODES:
            if additions is None or missing(p, seed, mode) == additions:
                yield p, seed, mode


def locate(profile, seed, mode):
    parent, path, device = recount.path_for(profile, seed, mode)
    if missing(profile, seed, mode):
        return TRACES, TRACES / device / str(seed) / (mode + ".json.gz"), device
    return parent, path, device


def check_frame(rows):
    old = {(p, s, m, c) for p, s, m in cells(additions=False) for c in CAPS}
    saved = Counter(
        (x["profile"], int(x["seed"]), x["policy"], int(x["cap"]))
        for x in rows
        if x["archive"] == "available"
    )
    if (
        len(set(DRAWS)) != 23
        or Counter(p for p, _ in DRAWS) != dict(zip(PROFILES, (12, 3, 4, 4)))
        or len(set(MODES)) != 17
        or set(AGENTS) != set(runs.AGENTS)
        or len(old) != 1026
        or saved != Counter(old)
        or len(list(cells(additions=True))) != 49
    ):
        raise ValueError("historical matrix or addition set changed")


def file_set(paths):
    files = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)}
    return {"files": len(files), "digest": digest(files)}


def design():
    check_frame(inputs.table(inputs.POINTS))
    repeats.verify_inputs()
    parent = seal.check()["root"]
    base = inputs.check()
    locations = [locate(*cell) for cell in cells(additions=False)]
    old = {p for _, p, _ in locations}
    receipts = {
        p for folder in {p for p, _, _ in locations} for p in (folder / "receipts").glob("*.json")
    }
    continuations = set((ROOT / "results/challenge/continuation").glob("*.json.gz"))
    if len(old) != 342 or len(continuations) != 8:
        raise ValueError("incomplete parent data")
    files = [
        HERE / p for p in ("__init__.py", "design.md", "frame.py", "collect.py", "criteria.py")
    ]
    files += [
        ROOT / p
        for p in (
            "scripts/repeats.py",
            "scripts/recount.py",
            "stability/inputs.py",
            "scripts/strongest.py",
            "scripts/recovery.py",
            "traces/recovery.json",
            "supplements/modules.json",
            "traces/development/reference.json",
            "tests/test_crossed_frame.py",
        )
    ]
    return dict(
        revision=PARENT,
        challenge=parent,
        comparison=base,
        paths={str(p.relative_to(ROOT)): file_hash(p) for p in sorted(files)},
        history=file_set(old),
        receipts=file_set(receipts),
        continuations=file_set(continuations),
        profiles=[list(d) for d in DRAWS],
        policies=list(MODES),
        checkpoints=list(CAPS),
        additional=[list(x) for x in cells(additions=True)],
        candidate=[CANDIDATE, 16],
        agents=list(AGENTS),
        extended=list(EXTENDED),
        bootstrap=[SEED, REPS],
    )


def check():
    data = read(LOCK)
    current = design()
    if data["design"] != current or data["root"] != digest(current):
        raise ValueError("different matrix or policy")
    return data["root"]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def create():
    if LOCK.exists() or OUT.exists() or TRACES.exists():
        raise ValueError("already sealed or opened")
    if git("status", "--porcelain") or git("rev-parse", "HEAD^") != PARENT:
        raise ValueError("commit the study design directly on the published parent")
    current = design()
    save(LOCK, dict(design=current, root=digest(current), revision=git("rev-parse", "HEAD")))
    return check()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", action="store_true")
    print(create() if p.parse_args().seal else check())
