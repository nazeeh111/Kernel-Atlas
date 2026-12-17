"""Compile the emitted source for SM89, SM90, SM100 or SM120 and exercise the named PTX entries.

These are independent, post-search functional tests. No timing is inferred from
instruction counts. Device math symbols are handled by the bounded interpreter.
"""

from __future__ import annotations

import argparse
import gzip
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
from atlas.core import OPS, ROOT, SCHEDULES, Task, atomic, emit, file_hash, read, save
from atlas.freeze import verify
from atlas.ir import identifier, unit
from scripts.ptx import decode, execute

ALL = [(op, code) for op in OPS for code in SCHEDULES]
EXPORTED = ROOT / "examples/selected"
ARCHES = ("sm_89", "sm_90")
BLACKWELL = ("sm_100", "sm_120")
VERSIONS = {a: ("8.7" if a in BLACKWELL else "8.0") for a in (*ARCHES, *BLACKWELL)}


def modules():
    """Bind the combined catalog and original, unaltered standalone units."""
    combined = unit(ALL)
    if (
        sha256(combined.encode()).hexdigest()
        != read(ROOT / "traces/ptx/summary.json")["unit_sha256"]
    ):
        raise ValueError("different source grid")
    yield "catalog", combined, {identifier(*pair): pair for pair in ALL}
    stored = read(EXPORTED / "manifest.json")
    expected = {}
    for r in stored["choices"]:
        if r["source"] is None:
            continue
        pair = r["task"]["op"], r["simulated_selection"]
        expected[f"{pair[0]}_{pair[1]}"] = pair
    if len(expected) != stored["programs"]:
        raise ValueError("different export count")
    for name, pair in sorted(expected.items()):
        text = (EXPORTED / (name + ".cu")).read_text()
        if text != emit(*pair):
            raise ValueError("unexpected specialization")
        yield name, text, {"atlas_generated": pair}


def compile_text(text, arch, work, llc):
    clang = shutil.which("clang++")
    if clang is None:
        raise ValueError("a compatible Clang CUDA front end is required")
    work.mkdir(parents=True, exist_ok=True)
    (work / "module.cu").write_text(text)
    start = time.monotonic()
    command = [
        "-std=c++17",
        "-x",
        "cuda",
        "--cuda-device-only",
        "--cuda-gpu-arch=" + arch,
        "-nocudainc",
        "-nocudalib",
        "-ffp-contract=off",
        "-O2",
        "-S",
        "-emit-llvm",
    ]
    subprocess.run(
        [
            clang,
            *command,
            "-include",
            str(ROOT / "kernels/frontend.h"),
            "module.cu",
            "-o",
            "module.ll",
        ],
        cwd=work,
        check=True,
        timeout=1200,
    )
    options = [
        "-march=nvptx64",
        "-mcpu=" + arch,
        "-mattr=+ptx" + VERSIONS[arch].replace(".", ""),
        "-O2",
    ]
    subprocess.run(
        [str(llc.resolve()), *options, "module.ll", "-o", "module.ptx"],
        cwd=work,
        check=True,
        timeout=1200,
    )
    elapsed = time.monotonic() - start
    proof = dict(
        source=file_hash(work / "module.cu"),
        ir=file_hash(work / "module.ll"),
        ptx=file_hash(work / "module.ptx"),
        shim=file_hash(ROOT / "kernels/frontend.h"),
        flags=command,
        options=options,
        compiler=subprocess.check_output([clang, "--version"], text=True).splitlines()[0],
        llc=file_hash(llc),
        compile_s=elapsed,
    )
    return proof, (work / "module.ptx").read_text()


def inspect(text, arch, expected, seed):
    def directive(name):
        values = re.findall(r"^\." + name + r"\s+([^\r\n]+)$", text, flags=re.M)
        if len(values) != 1:
            raise ValueError("ambiguous module directive")
        return values[0].strip()

    if (
        arch not in VERSIONS
        or directive("target") != arch
        or directive("version") != VERSIONS[arch]
        or directive("address_size") != "64"
    ):
        raise ValueError("incorrect architecture or PTX version")
    matches = list(re.finditer(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)\(", text))
    if sorted(m[1] for m in matches) != sorted(expected):
        raise ValueError("unexpected entry points")
    results = {}
    for i, match in enumerate(matches):
        name = match[1]
        op, code = expected[name]
        end = matches[i + 1].start() if (i + 1) < len(matches) else len(text)
        body = text[match.end() : end].split("{", 1)[1]
        prog = decode(name, body)
        schedule = SCHEDULES[code]
        cases = []
        for j, (m, n, k, stride) in enumerate(
            (
                (7, 31, 17, 2),
                (3, 67, 1, 1),
                (1, schedule.block * schedule.width + 1, 3, 3),
                (11, 9, 5, 1),
            )
        ):
            shape = Task(op, m, n, k if op in OPS[:2] else 1, stride)
            case = execute(prog, shape, schedule, seed + j, j == 3)
            if case["word_stores"] != shape.rows * shape.cols or case["max_error_fraction"] > 1:
                raise ValueError("runtime contract failure")
            cases.append(case)
        results[name] = dict(op=op, code=code, static_instructions=len(prog[1]), cases=cases)
    return results


def evaluate(folder, work, llc=None, *, full=True, arches=ARCHES):
    lock = verify()
    summary = []
    for arch in arches:
        seed = 244000 + int(arch.removeprefix("sm_")) * 100
        catalog = None
        for name, text, expected in modules():
            assembly = folder / arch / (name + ".ptx.gz")
            trace = folder / arch / (name + ".json.gz")
            if trace.exists():
                record = load_panel(trace)
                ptx = gzip.decompress(assembly.read_bytes()).decode()
                build = record["build"]
                if (
                    build["ptx"] != sha256(ptx.encode()).hexdigest()
                    or build["source"] != sha256(text.encode()).hexdigest()
                    or build["shim"] != file_hash(ROOT / "kernels/frontend.h")
                    or record["seed"] != seed
                    or record["freeze"] != lock["root"]
                    or record["target"] != arch
                    or set(record["checks"]) != set(expected)
                ):
                    raise ValueError("inconsistent checkpoint")
                if full:
                    equivalent(inspect(ptx, arch, expected, seed), record["checks"])
            else:
                if not llc:
                    raise ValueError("missing target artifact, supply --llc for a fresh build")
                build, ptx = compile_text(text, arch, work / arch / name, llc)
                start = time.monotonic()
                results = inspect(ptx, arch, expected, seed)
                record = dict(
                    target=arch,
                    seed=seed,
                    freeze=lock["root"],
                    build=build,
                    checks=results,
                    host_interpreter_s=time.monotonic() - start,
                )
                atomic(assembly, gzip.compress(ptx.encode(), mtime=0))
                store_panel(trace, record)
            if name == "catalog":
                catalog = record["checks"]
            else:
                for label, pair in expected.items():
                    # Every standalone entry must execute like the isolated
                    # specialization in the combined unit, including loads and stores.
                    equivalent(
                        catalog[identifier(*pair)]["cases"], record["checks"][label]["cases"]
                    )
            cases = [c for item in record["checks"].values() for c in item["cases"]]
            summary.append(
                dict(
                    target=arch,
                    source=name,
                    entries=len(expected),
                    tests=len(cases),
                    ptx_sha256=build["ptx"],
                    peak_error_fraction=max(r["max_error_fraction"] for r in cases),
                    stores=sum(r["word_stores"] for r in cases),
                )
            )
            print(arch, name, len(cases), "functional cases", flush=True)
    return dict(
        scope="post-search functional PTX execution",
        modules=summary,
        tests=sum(d["tests"] for d in summary),
        gpu_action="keep",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=ROOT / "scratch/target-ptx")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--llc", type=Path)
    parser.add_argument(
        "--blackwell", action="store_true", help="check SM100 and SM120 modules in PTX 8.7"
    )
    args = parser.parse_args()
    result = evaluate(
        args.traces, args.work, args.llc, arches=BLACKWELL if args.blackwell else ARCHES
    )
    save(args.out, result)
    print(result["tests"], "total tests")
