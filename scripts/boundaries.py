"""Fresh device-IR lowering followed by exact host FP32 boundary comparisons."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import OPS, ROOT, SCHEDULES, atomic, file_hash, read, save
from atlas.freeze import verify
from atlas.ir import compile_ir, unit
from scripts.ptx import entries

CHECKER = ROOT / "tests/boundaries.cpp"
PAIRS = sorted((op, c) for op in OPS for c in SCHEDULES)
OPTIONS = [
    "-std=c++17",
    "-O2",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all",
    "-I.",
]


def test(work, llc):
    work = work.resolve()
    started = time.monotonic()
    _, build = compile_ir(PAIRS, work, llc)
    compiler = shutil.which("clang++")
    executable = work / "boundaries"
    subprocess.run(
        [compiler, *OPTIONS, str(CHECKER), "lanes.o", "-o", str(executable)],
        cwd=work,
        check=True,
        timeout=1200,
    )
    compilation = time.monotonic() - started
    started = time.monotonic()
    result = subprocess.run(
        [str(executable)], cwd=work, text=True, capture_output=True, timeout=900
    )
    elapsed = time.monotonic() - started
    if result.returncode or "runtime error:" in result.stderr or "Sanitizer:" in result.stderr:
        raise RuntimeError(result.stderr[:600])
    return dict(
        backend="host-adapted CUDA IR",
        build=build,
        oracle=file_hash(CHECKER),
        harness_flags=OPTIONS,
        compile_wall_s=compilation,
        test_wall_s=elapsed,
        cases=[json.loads(s) for s in result.stdout.splitlines()],
    )


def bodies(text):
    # LLVM includes the emission ordinal in basic block labels. Keep each
    # function name, all instructions and all within-function branch targets.
    result = {}
    for ordinal, (name, body) in enumerate(entries(text)):
        if name in result:
            raise ValueError("duplicate assembly entry")
        clean = re.sub(r"//[^\n]*", "", body)
        clean = clean.replace("$L__BB" + str(ordinal) + "_", "$L__BB_")
        result[name] = " ".join(clean.split())
    if len(result) != len(PAIRS):
        raise ValueError("incomplete assembly")
    return result


def check(record, assembly=None):
    verify()
    build = record["build"]
    catalog = read(ROOT / "traces/ptx/summary.json")
    if not (
        record["backend"] == "host-adapted CUDA IR"
        and record["oracle"] == file_hash(CHECKER)
        and record["harness_flags"] == OPTIONS
        and build["kernels"] == len(PAIRS)
        and build["sdk_shim"] == file_hash(ROOT / "kernels/frontend.h")
        and build["unit"] == sha256(unit(PAIRS).encode()).hexdigest()
        and build["engine"] == "clang-cuda-device-ir"
    ):
        raise ValueError("changed boundary evidence")
    same_order = matched = None
    if "ptx" in build:
        actual = gzip.decompress(assembly.read_bytes())
        known = gzip.decompress((ROOT / "traces/ptx/catalog.ptx.gz").read_bytes())
        if (
            sha256(actual).hexdigest() != build["ptx"]
            or sha256(known).hexdigest() != catalog["sha256"]
        ):
            raise ValueError("unbound PTX")
        same_order = actual == known
        left, right = bodies(actual.decode()), bodies(known.decode())
        matched = sum(code == right.get(label) for label, code in left.items())
        if matched != len(PAIRS):
            raise ValueError("different compiled lane instructions")
    rows = record["cases"]
    expected = [(op, code, s) for op, code in PAIRS for s in range(1, 4)]
    for case, (op, code, stride) in zip(rows, expected, strict=True):
        v = SCHEDULES[code]
        ident = ((OPS.index(op) * 512 + v.block) * 16 + v.width) * 2 + v.striped
        for k, want in dict(
            code=code,
            stride=stride,
            operator=OPS.index(op),
            cells=17 * 127,
            guards=True,
            inputs_intact=True,
            dispatch=ident,
        ).items():
            equivalent(want, case[k])
        if any(
            type(case[k]) is not int or not 0 < case[k] < case["cells"]
            for k in ("subnormal", "large", "zero")
        ):
            raise ValueError("missing numerical class")
    return dict(
        programs=len(PAIRS),
        cases=len(rows),
        identical_ptx_files=same_order,
        matching_instruction_bodies=matched,
        **{k: sum(c[k] for c in rows) for k in ("cells", "subnormal", "large", "zero")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT / "scratch/boundary-check")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--llc", type=Path)
    p.add_argument("--recompute", type=Path)
    args = p.parse_args()
    if args.recompute:
        result = load_panel(args.recompute)
        assembly = args.recompute.with_name("boundary.ptx.gz")
    else:
        result = test(args.work, args.llc)
        store_panel(args.out / "cases.json.gz", result)
        assembly = args.out / "boundary.ptx.gz"
        if args.llc:
            atomic(assembly, gzip.compress((args.work / "kernels.ptx").read_bytes(), mtime=0))
    summary = check(result, assembly)
    save(args.out / "summary.json", summary)
    print(summary)
