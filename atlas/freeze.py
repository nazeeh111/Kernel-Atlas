"""Lock the decision inputs and validation operating point before target access."""

from __future__ import annotations

import subprocess

from .core import ROOT, digest, file_hash, read, save

LOCK = ROOT / "protocols/freeze.json"


def inputs():
    fixed = [ROOT / "traces/source.json.gz"]
    for glob in (
        "atlas/*.py",
        "kernels/*.cpp",
        "kernels/*.h",
        "kernels/*.cuh",
        "protocols/*.json",
        "traces/grid/*.json",
        "traces/ptx/*.json",
        "traces/ptx/*.gz",
        "traces/replay/W6600*",
        "traces/development/*.*",
        "traces/development/receipts/*.json",
        "traces/panels/*.json.gz",
    ):
        fixed.extend(p for p in ROOT.glob(glob) if p != LOCK and "_W7800." not in p.name)
    fixed += [
        ROOT / ("scripts/" + name + ".py")
        for name in ("extract", "study", "replay", "rebuild", "analyze", "ptx")
    ]
    fixed += [ROOT / "docs/protocol.md", ROOT / "docs/baselines.md"]
    return sorted(set(fixed))


def hashes():
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in inputs()}


def verify():
    lock = read(LOCK)
    actual = hashes()
    if actual != lock["files"] or digest(actual) != lock["root"]:
        changed = sorted(
            k for k in actual.keys() | lock["files"].keys() if actual.get(k) != lock["files"].get(k)
        )
        raise ValueError("freeze mismatch: " + str(changed))
    if read(ROOT / "traces/development/reference.json") != lock["comparison"]:
        raise ValueError("reference changed")
    return lock


def create():
    if LOCK.exists():
        raise ValueError("freeze already exists")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    files = hashes()
    if git("status", "--porcelain", "--", *files):
        raise ValueError("commit all protocol inputs before freezing")
    from .archive import load_panel
    from .experiment import operating_points, select_reference
    from .simulator import DESIGN

    folder = ROOT / "traces/development"
    runs = [load_panel(folder / (mode + ".json.gz")) for mode in DESIGN["comparators"]]
    points = operating_points(runs)
    if points != read(folder / "points.json"):
        raise ValueError("validation summaries do not reproduce")
    reference = dict(policy=select_reference(points), checkpoint=max(DESIGN["checkpoints"]))
    if reference != read(folder / "reference.json"):
        raise ValueError("wrong validation reference")
    save(
        LOCK,
        dict(
            files=files,
            root=digest(files),
            source_commit=git("rev-parse", "HEAD"),
            comparison=reference,
            primary=DESIGN["primary"],
            rule="Targets sealed until this manifest is committed",
        ),
    )
    return verify()


if __name__ == "__main__":
    import sys

    result = create() if sys.argv[1:] == ["--create"] else verify()
    print(result["root"], result["comparison"])
