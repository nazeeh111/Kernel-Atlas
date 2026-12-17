"""Pin the new protocol and projected sources before obtaining target files."""

from __future__ import annotations

import subprocess

from atlas.core import ROOT, digest, file_hash, read, save
from atlas.freeze import verify as verify_original

from .panels import BASE, HERE, catalog

LOCK = HERE / "seal.json"


def files():
    files = sorted(
        [
            *HERE.glob("*.py"),
            HERE / "reservation.json",
            HERE / "design.md",
            ROOT / "scripts/report.py",
            ROOT / "scripts/import_panel.py",
            ROOT / "tests/test_replication.py",
            *BASE.glob("sources/*.json.gz"),
        ]
    )
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}


def identity():
    return dict(parent=verify_original()["root"], files=files())


def verify():
    lock = read(LOCK)
    meta = identity()
    if any(lock[k] != meta[k] for k in meta) or lock["root"] != digest(meta):
        raise ValueError("Turing prediction study changed")
    return lock


def create():
    if LOCK.exists() or (BASE / "target").exists() or (BASE / "forecasts").exists():
        raise ValueError("existing study")
    catalog()
    meta = identity()

    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()

    if git("status", "--porcelain", "--", *meta["files"]):
        raise ValueError("commit sources and design before freezing")
    save(LOCK, dict(**meta, root=digest(meta), commit=git("rev-parse", "HEAD")))
    return verify()


if __name__ == "__main__":
    import sys

    print((create() if sys.argv[1:] == ["--create"] else verify())["root"])
