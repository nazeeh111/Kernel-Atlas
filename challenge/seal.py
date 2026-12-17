"""Freeze the final transfer policy, budgets, seeds, archive and evaluation."""

from __future__ import annotations

import subprocess

from atlas.checks import equivalent
from atlas.core import ROOT, digest, file_hash, read, save
from followup.experiment import AGENTS
from followup.experiment import check as parent

from .chooser import CAPS
from .development import FOLDER, evaluate
from .report import CAP
from .runs import BASE, HERE, MODES, PAIRS, PROFILES, RES

LOCK = HERE / "seal.json"


def identity():
    previous = parent()
    if previous["root"] != RES["previous"] or previous["study"]["original"] != RES["primary"]:
        raise ValueError("wrong locked search or source")
    if len(PAIRS) != len(set(PAIRS)) or len(PAIRS) != 8 or len(MODES) != 17 or CAP != 16:
        raise ValueError("missing declared endpoint")
    paths = [
        *HERE.glob("*.py"),
        HERE / "design.md",
        HERE / "reservation.json",
        *FOLDER.glob("*.json*"),
        ROOT / "tests/test_challenge.py",
    ]
    return dict(
        previous=previous["root"],
        files={str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)},
        profiles=PROFILES,
        checkpoints=list(CAPS),
        point=CAP,
        agents=list(AGENTS),
        methods=MODES,
        selected=read(FOLDER / "selected.json")["selected"],
    )


def check():
    current = identity()
    stored = read(LOCK)
    equivalent(stored["design"], current)
    if stored["root"] != digest(current):
        raise ValueError("changed study")
    return stored


def create():
    if (
        LOCK.exists()
        or (BASE / "open.json").exists()
        or any((BASE / name).exists() for name in PROFILES)
    ):
        raise ValueError("study already frozen or opened")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    current = identity()
    if git("status", "--porcelain", "--", *current["files"]):
        raise ValueError("uncommitted design")
    evaluate(FOLDER, full=True, require=True)
    equivalent(identity(), current)
    save(LOCK, dict(design=current, root=digest(current), source_commit=git("rev-parse", "HEAD")))
    return check()
