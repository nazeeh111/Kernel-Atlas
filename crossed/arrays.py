"""Run the selected lane function on supplied host arrays without installing a GPU kernel."""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import tempfile
import time
from array import array
from hashlib import sha256
from itertools import islice
from pathlib import Path

from atlas.core import OPS, ROOT, SCHEDULES, emit, file_hash
from stability.rebuild import TASKS

from .optimizer import EXAMPLE, replay

DRIVER = ROOT / "examples/replay_input.cpp"


def lengths(t):
    cells = t.rows * t.cols
    if t.op in ("gemm", "distance"):
        return t.rows * t.inner, t.inner * t.cols
    if t.op == "bias_relu":
        return cells, t.cols
    if t.op == "transpose":
        return cells, 0
    return cells, cells


def packed(values, count):
    data = array("f", islice(iter(values), count + 1))
    if data.itemsize != 4 or len(data) != count or not all(map(math.isfinite, data)):
        raise ValueError("expected the exact number of finite FP32 values")
    return data.tobytes()


def prepared(t, code, source):
    """Only regenerated code from the finite catalog is ever passed to the compiler."""
    text = emit(t.op, code).encode()
    if source.is_symlink() or not source.is_file() or source.read_bytes() != text:
        raise ValueError("export and approved template differ")
    return text


def execute(t, code, source, x, y):
    text = prepared(t, code, source)
    sizes = lengths(t)
    data = packed(x, sizes[0]) + packed(y, sizes[1])
    if not sizes[1]:
        data += array("f", [0.0]).tobytes()
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("C++17 compiler with ASan and UBSan required")
    start = time.monotonic()
    flags = [
        "-std=c++17",
        "-O1",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-fno-omit-frame-pointer",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
    ]
    for label, value in (
        ("ROWS", t.rows),
        ("COLS", t.cols),
        ("INNER", t.inner),
        ("STRIDE", t.stride),
    ):
        flags.append(f"-DINPUT_{label}={value}")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        work = Path(directory)
        (work / "selected.cu").write_bytes(text)
        (work / "replay.cpp").write_bytes(DRIVER.read_bytes())
        subprocess.run(
            [compiler, *flags, "replay.cpp", "-o", "candidate"], cwd=work, check=True, timeout=1200
        )
        binary = file_hash(work / "candidate")
        raw = subprocess.run(
            [str(work / "candidate")],
            input=data,
            cwd=work,
            capture_output=True,
            check=True,
            timeout=1200,
        )
    result = array("f")
    result.frombytes(raw.stdout)
    ident, blocks, error = raw.stderr.decode().split()
    s = SCHEDULES[code]
    expected = ((OPS.index(t.op) * 512 + s.block) * 16 + s.width) * 2 + s.striped
    count = t.rows * t.cols
    tile = s.block * s.width
    if (
        int(ident) != expected
        or len(result) != count
        or not 0 <= float(error) <= 1
        or int(blocks) != (count + tile - 1) // tile
        or not all(map(math.isfinite, result))
    ):
        raise ValueError("wrong dispatch or incomplete output")
    receipt = dict(
        task=t.id,
        source_sha256=sha256(text).hexdigest(),
        cells=count,
        output_sha256=sha256(raw.stdout).hexdigest(),
        dispatch=int(ident),
        grid_x=int(blocks),
        block_x=s.block,
        max_error_over_bound=float(error),
        binary=binary,
        wall_s=time.monotonic() - start,
        scope="instrumented native host replay, includes build time",
        gpu_action="keep",
    )
    return result, receipt


def run(campaign, task_id, x, y):
    if task_id not in TASKS:
        raise ValueError("choose an exact task identifier from decisions.csv")
    _, rows = replay(Path(campaign))
    row = next(d for d in rows if d["checkpoint"] == 16 and d["task"] == task_id)
    if row["source"] is None:
        return None, dict(task=task_id, gpu_action="keep", reason="no simulated admission")
    return execute(
        TASKS[task_id], row["simulated_selection"], Path(campaign) / "kernels" / row["source"], x, y
    )


def read_array(path, count):
    if path.stat().st_size != 4 * count:
        raise ValueError("expected a native-endian flat FP32 input")
    values = array("f")
    with path.open("rb") as stream:
        values.fromfile(stream, count)
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--task", choices=tuple(TASKS), default=EXAMPLE)
    p.add_argument("--x", type=Path)
    p.add_argument("--y", type=Path)
    p.add_argument("--out", type=Path, help="new raw FP32 file, omitted for a dry readout")
    args = p.parse_args()
    t = TASKS[args.task]
    nx, ny = lengths(t)
    if args.out and (
        args.out.exists() or args.out.resolve().is_relative_to(args.campaign.resolve())
    ):
        p.error("choose a new output outside the campaign")
    if args.x or args.y:
        if not args.x or bool(ny) != bool(args.y):
            p.error("supply --x and --y, except for transpose which takes --x only")
        x = read_array(args.x, nx)
        y = read_array(args.y, ny) if ny else ()
    else:
        x = (((i * 11) % 37 - 18) / 16.0 for i in range(nx))
        y = ((j % 13 - 6) / 8.0 for j in range(ny))
    out, record = run(args.campaign, args.task, x, y)
    print(record)
    if out is not None:
        print("First eight FP32 outputs", out[:8].tolist())
        if args.out:
            with args.out.open("xb") as stream:
                out.tofile(stream)
