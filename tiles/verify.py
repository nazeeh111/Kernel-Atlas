"""Rebuild and exercise register tiles, or validate all published PTX offline."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

from atlas import core
from atlas.checks import equivalent
from atlas.core import ROOT, Task, atomic, file_hash, read, save
from atlas.host import hidden
from atlas.metrics import compare
from atlas.simulator import load_tasks
from scripts import ptx as frozen
from tiles import generate, ptx

FLAT = "b64w8s"
SPEC = core.SCHEDULES[FLAT]
EXAMPLES = ROOT / "examples/tiles"
CASES = (
    (1, 1, 1, 3),
    (3, 33, 7, 2),
    (16, 32, 33, 1),
    (17, 33, 9, 3),
    (32, 64, 8, 1),
    (9, 27, 65, 2),
    (8, 31, 1, 1),
)
SEED = 417311


def sources():
    tile, selection = generate.select()
    files = read(EXAMPLES / "transfer.json")
    hashes = {}
    for op in generate.OPS:
        f = EXAMPLES / (op + ".cu")
        if f.read_text() != generate.emit(op, tile):
            raise ValueError("different emitted code")
        hashes[op] = file_hash(f)
    if dict(selection, sources=hashes) != files:
        raise ValueError("changed schedule or source")
    return tile, hashes


def loads(t, s):
    def active(n, b, w):
        return n // b * w + min(w, n % b)

    return t.inner * (
        t.rows * active(t.cols, s.n, s.lanes_n)
        + t.cols * active(t.rows, s.m, s.lanes_m)
    )


def build_ptx(llc, work, out):
    work.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    flags = [
        "-std=c++17",
        "-x",
        "cuda",
        "--cuda-device-only",
        "-nocudainc",
        "-nocudalib",
        "--cuda-gpu-arch=sm_80",
        "-O2",
        "-ffp-contract=off",
        "-S",
        "-emit-llvm",
    ]
    t0 = time.monotonic()
    for op in generate.OPS:
        for version in ("flat", "tile"):
            basename = op + "-" + version
            text = (
                core.emit(op, FLAT)
                if version == "flat"
                else (EXAMPLES / (op + ".cu")).read_text()
            )
            (work / (basename + ".cu")).write_text(text)
            subprocess.run(
                [
                    "clang++",
                    *flags,
                    "-include",
                    str(ROOT / "kernels/frontend.h"),
                    basename + ".cu",
                    "-o",
                    basename + ".ll",
                ],
                cwd=work,
                check=True,
                timeout=600,
            )
            subprocess.run(
                [
                    str(llc.resolve()),
                    "-march=nvptx64",
                    "-mcpu=sm_80",
                    "-mattr=+ptx70",
                    "-O2",
                    basename + ".ll",
                    "-o",
                    basename + ".ptx",
                ],
                cwd=work,
                check=True,
                timeout=600,
            )
            atomic(out / (basename + ".ptx"), (work / (basename + ".ptx")).read_bytes())
    return {
        "build_s": time.monotonic() - t0,
        "compiler": subprocess.check_output(
            ["clang++", "--version"], text=True
        ).splitlines()[0],
        "llc": file_hash(llc),
        "flags": flags,
    }


def functional(folder):
    t, sums = sources()
    rows = []
    for op in generate.OPS:
        tile = (folder / (op + "-tile.ptx")).read_text()
        original = (folder / (op + "-flat.ptx")).read_text()
        a = ptx.decode(tile, "atlas_register_tile")
        b = ptx.decode(original, "atlas_generated")
        other = frozen.decode(*next(frozen.entries(original)))
        for j, shape in enumerate(CASES):
            task = Task(op, *shape)
            seed = SEED + j
            edge = j % 2 == 1
            r = ptx.run(a, task, t.block, t.blocks(task), seed, edge)
            s = ptx.run(
                b,
                task,
                SPEC.block,
                math.ceil(task.rows * task.cols / (SPEC.block * SPEC.width)),
                seed,
                edge,
            )
            equivalent(s, frozen.execute(other, task, SPEC, seed, edge))
            if (
                r["word_loads"] != loads(task, t)
                or s["word_loads"] != 2 * task.inner * task.rows * task.cols
            ):
                raise ValueError(
                    "load count does not agree with the independent combinatorial model"
                )
            rows.append({"tile": r, "flat": s})
    return {
        "cases": rows,
        "ptx": {p.name: file_hash(p) for p in sorted(folder.glob("*.ptx"))},
        "sources": sums,
        "baseline": FLAT,
        "hardware_action": "keep",
        "scope": "functional SM80 PTX interpretation",
    }


def host_build(op, tile, folder, audit):
    folder.mkdir(parents=True, exist_ok=True)
    marker = '#include "lane.cuh"'
    base = (ROOT / "kernels/host.cpp").read_text()
    if base.count(marker) != 1:
        raise ValueError("host hook missing")
    # Instrument these exact emitted bytes using the original CPU test harness.
    code = (EXAMPLES / (op + ".cu")).read_text()
    if audit:
        code = (
            "#define WRITE_TILE(idx, value) do { ATLAS_HIT(idx); z[idx]=(value); } while(0)\n"
            + code
        )
    (folder / "transfer.cpp").write_text(base.replace(marker, marker + "\n" + code))
    index = generate.OPS.index(op)
    run = f"""{{{index},"tile",[](const float* x,const float* y,float* z,int m,int n,int k,int s){{
      launched={8010 + index};
      int count=((m+TILE_M-1)/TILE_M)*((n+TILE_N-1)/TILE_N);
      for(int g=count-1;g>=0;--g) for(int l=LANES_M*LANES_N-1;l>=0;--l)
        tile_lane<MODE,TILE_M,TILE_N,TILE_K,LANES_M,LANES_N>(x,y,z,m,n,k,s,g,l);
    }}}},"""
    (folder / "registry.inc").write_text(run)
    flags = [
        "-std=c++17",
        "-O1" if audit else "-O3",
        "-ffp-contract=off",
        "-fno-fast-math",
    ]
    if audit:
        flags += [
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-DATLAS_AUDIT",
        ]
    if platform.system() == "Darwin":
        flags += ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
    start = time.monotonic()
    subprocess.run(
        ["clang++", *flags, "-I", str(ROOT / "kernels"), "transfer.cpp", "-o", "check"],
        check=True,
        cwd=folder,
        timeout=600,
    )
    return {
        "build_s": time.monotonic() - start,
        "flags": flags,
        "file": file_hash(folder / "transfer.cpp"),
        "registry": file_hash(folder / "registry.inc"),
    }


def cases(op, audit):
    pairs = [(op, "tile")]
    if audit:
        yield from hidden(pairs, SEED + 200)
        for j, t in enumerate(t for t in load_tasks("test") if t.op == op):
            yield t, "tile", SEED + 240 + j, 0, 0
        for j, (m, n, k, s) in enumerate(
            ((15, 31, 31, 3), (16, 32, 32, 1), (17, 33, 33, 2), (3, 5, 2048, 3))
        ):
            yield Task(op, m, n, k, s), "tile", SEED + 300 + j, 2 if j % 2 else 4, 0
    else:
        yield Task(op, 127, 193, 64), "tile", SEED + 401, 0, 41


def host(folder):
    tile, sums = sources()
    results = []
    for op in generate.OPS:
        index = generate.OPS.index(op)
        for audit in (True, False):
            work = folder / op / ("instrumented" if audit else "timed")
            build = host_build(op, tile, work, audit)
            cases_ = list(cases(op, audit))
            lines = "".join(
                f"{index} tile {t.rows} {t.cols} {t.inner} {t.stride} {seed} {pat} {reps}\n"
                for t, _, seed, pat, reps in cases_
            )
            start = time.monotonic()
            raw = subprocess.run(
                ["./check"],
                cwd=work,
                check=True,
                text=True,
                input=lines,
                stdout=subprocess.PIPE,
                env=dict(
                    os.environ,
                    VECLIB_MAXIMUM_THREADS="1",
                    ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
                    UBSAN_OPTIONS="halt_on_error=1",
                ),
                timeout=1200,
            )
            records = [
                dict(json.loads(line), task=t.id, seed=seed, pattern=pattern)
                for line, (t, _, seed, pattern, _) in zip(
                    raw.stdout.splitlines(), cases_, strict=True
                )
            ]
            results.append(
                {
                    "op": op,
                    "build": build,
                    "cases": records,
                    "audit": audit,
                    "elapsed_s": time.monotonic() - start,
                }
            )
            save(work / "record.json", results[-1])
            print(op, "audit" if audit else "host timing", len(records), flush=True)
    return {
        "builds": results,
        "sources": sums,
        "host": platform.machine(),
        "system": platform.system(),
    }


def host_report(raw):
    _, sums = sources()
    if raw["sources"] != sums:
        raise ValueError("changed source")
    summary = {}
    total = 0
    for item, (op, audit) in zip(
        raw["builds"],
        [(op, b) for op in generate.OPS for b in (True, False)],
        strict=True,
    ):
        if (item["op"], item["audit"]) != (op, audit):
            raise ValueError("wrong block")
        for r, (t, _, seed, pattern, reps) in zip(
            item["cases"], cases(op, audit), strict=True
        ):
            if (
                (r["task"], r["seed"], r["pattern"], r["cells"], r["dispatch"])
                != (t.id, seed, pattern, t.rows * t.cols, 8010 + generate.OPS.index(op))
                or not all(r[k] is True for k in ("inputs_intact", "guards", "fp32"))
                or not 0 <= r["error_over_bound"] <= 1
            ):
                raise ValueError("inconsistent transfer case")
            if audit:
                if (
                    r.get("unique_writes") is not True
                    or "-fsanitize=address,undefined" not in item["build"]["flags"]
                ):
                    raise ValueError("missing safety checks")
                total += 1
            else:
                summary[op] = {}
                for label in ("kernel", "pipeline"):
                    times = r["timing_us"][label]
                    wanted = {"compiled", "generated"}
                    if op == "gemm" and raw["system"] == "Darwin":
                        wanted.add("accelerate")
                    if set(times) != wanted or any(
                        len(t) != reps for t in times.values()
                    ):
                        raise ValueError("incomplete timings")
                    summary[op][label] = compare(times, alpha=0.025)
    return {
        "summary": summary,
        "audit_cases": total,
        "scope": "CPU simulation of transferred tile and host baselines",
        "hardware_action": "keep",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--llc", type=Path)
    p.add_argument("--work", type=Path, default=ROOT / "scratch/tiles")
    p.add_argument("--out", type=Path, default=ROOT / "traces/tiles")
    args = p.parse_args()
    if args.llc:
        if any(
            (args.out / f).exists()
            for f in ("assembly.json", "checks.json", "host.json", "host-results.json")
        ):
            raise ValueError("use a fresh directory")
        sources()
        save(
            args.out / "assembly.json",
            build_ptx(args.llc, args.work / "compiler", args.out),
        )
        save(args.out / "checks.json", functional(args.out))
        data = host(args.work / "cpu")
        save(args.out / "host.json", data)
        save(args.out / "host-results.json", host_report(data))
    else:
        equivalent(read(args.out / "checks.json"), functional(args.out))
        equivalent(
            read(args.out / "host-results.json"),
            host_report(read(args.out / "host.json")),
        )
    print("Verified PTX pairs", len(CASES) * len(generate.OPS), "GPU action keep")


if __name__ == "__main__":
    main()
