"""Package an offline simulator and a verified example from an explicit file list."""

from __future__ import annotations

import argparse
import gzip
import io
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel
from atlas.core import ROOT, read
from scripts import check_demo, check_result
from scripts.release_check import BAD, EXCLUDE

SOURCES = (
    "protocols/freeze.json",
    "supplements/lock.json",
    "followup/freeze.json",
    "challenge/seal.json",
    "scripts/repeats.py",
    "scripts/batch.py",
    "scripts/import_panel.py",
    "scripts/recount.py",
    "scripts/check_demo.py",
    "scripts/check_result.py",
    "protocols/split.json",
    "results/crossed/decisions.json.gz",
    "results/crossed/points.csv",
    "results/crossed/summary.json",
    "results/crossed-costs/workers.csv",
    "results/crossed-costs/stages.csv",
    "results/crossed-costs/summary.json",
    "examples/crossed/manifest.json",
    "scripts/application.py",
    "scripts/transfer.py",
    "examples/application.cpp",
    "examples/bias_relu.cu",
    "examples/silu_gate.cu",
    "traces/host-replication/graph.json",
    "traces/test/atlas.json.gz",
    "crossed/economics.py",
    "crossed/invocations.py",
    "crossed/deadline.py",
    "crossed/arrays.py",
    "examples/replay_input.cpp",
    "crossed/__init__.py",
    "crossed/__main__.py",
    "crossed/optimizer.py",
    "crossed/rebuild.py",
    "crossed/evidence.py",
    "crossed/collect.py",
    "crossed/frame.py",
    "crossed/readback.py",
    "stability/__init__.py",
    "stability/inputs.py",
    "stability/rebuild.py",
    "kernels/README.md",
    "examples/ada-device.json",
)


def files():
    names = set(SOURCES)
    for name in SOURCES[:4]:
        obj = read(ROOT / name)
        names.update(obj.get("design", obj.get("study", obj))["files"])
    for path in read(ROOT / "examples/crossed/manifest.json")["files"]:
        if Path(path).name != path or not (path.endswith(".cu") or path == "selections.csv"):
            raise ValueError("unexpected export path")
        names.add("examples/crossed/" + path)
    primary = load_panel(ROOT / "traces/test/atlas.json.gz")
    for family in primary["families"]:
        for q in family["requests"]:
            if not re.fullmatch("[0-9a-f]{64}", q["key"]):
                raise ValueError("invalid recorded query")
            names.add("traces/test/receipts/" + q["key"] + ".json")
    return {name: ROOT / name for name in names}


def write(campaign, proof, output):
    if output.exists():
        raise FileExistsError("choose a fresh output filename")
    checked = check_demo.verify(campaign, proof)
    check_demo.graph_check(campaign)
    if checked["task"] != "bias_relu-512x1024x1-s1":
        raise ValueError("the example guide describes the registered transfer")
    check_result.result()
    selected = files()
    selected["README.md"] = ROOT / "docs/demo.md"
    committed = [str(p.relative_to(ROOT)) for p in selected.values()]
    if subprocess.check_output(["git", "status", "--porcelain", "--", *committed], cwd=ROOT):
        raise ValueError("commit the simulator inputs first")
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if not re.fullmatch("[a-f0-9]{40}", version):
        raise ValueError("unexpected Git identity")
    for name in ("summary.json", "trace.json.gz", "decisions.csv"):
        selected["example/" + name] = campaign / name
    for path in (campaign / "kernels").glob("*.cu"):
        selected["example/kernels/" + path.name] = path
    for name in ("starts.json", "checks.json", "sanitize-16.json.gz", "ir-16.json.gz", "ir-16.ptx"):
        selected["example-proof/" + name] = proof / name
    output.parent.mkdir(exist_ok=True, parents=True)
    archive = io.BytesIO()
    with ZipFile(archive, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as z:

        def include(name, data):
            path = Path(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or set(path.parts) & EXCLUDE
                or path.suffix
                not in (
                    ".cu",
                    ".cpp",
                    ".cuh",
                    ".h",
                    ".ptx",
                    ".json",
                    ".gz",
                    ".md",
                    ".py",
                    ".csv",
                    ".txt",
                )
                or BAD.search(gzip.decompress(data) if name.endswith(".gz") else data)
            ):
                raise ValueError("unapproved member " + name)
            info = ZipInfo("Kernel-Atlas-Demo/" + name, date_time=(2026, 12, 20, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)

        for name, p in sorted(selected.items()):
            if p.is_symlink() or not p.is_file():
                raise ValueError("missing or indirect source " + name)
            include(name, p.read_bytes())
        include("REVISION.txt", (version + "\n").encode())
    with ZipFile(archive) as check:
        if check.testzip() or len(check.namelist()) != len(selected) + 1:
            raise ValueError("damaged example archive")
    with output.open("xb") as stream:
        stream.write(archive.getbuffer())
    print(len(selected) + 1, "members from", version)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write(args.campaign, args.proof, args.out)
