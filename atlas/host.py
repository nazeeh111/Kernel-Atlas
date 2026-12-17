"""Checked host execution of CUDA lane semantics, including fresh ASan/UBSan builds."""

from __future__ import annotations

import json
import platform
import random
import shutil
import subprocess
import tempfile
import time
from hashlib import sha256
from pathlib import Path

from .core import OPS, ROOT, SCHEDULES, Task, digest, emit, file_hash
from .metrics import compare, payback


def build(pairs, directory, audit=False):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    registry = []
    for op, code in sorted(set(pairs)):
        s = SCHEDULES[code]
        n = OPS.index(op)
        registry.append(f'{{{n}, "{s.code}", candidate<{n},{s.block},{s.width},{s.striped}>}},')
    if not registry:
        raise ValueError("empty schedule set")
    (directory / "registry.inc").write_text("\n".join(registry) + "\n")
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("a C++17 compiler is required")
    exe = directory / "checker"
    flags = ["-std=c++17", "-ffp-contract=off", "-fno-fast-math"]
    if audit:
        flags += [
            "-O1",
            "-DATLAS_AUDIT",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer",
        ]
    else:
        flags += ["-O3"]
    if platform.system() == "Darwin":
        flags += ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
    cmd = [compiler, *flags, "-I", str(directory), str(ROOT / "kernels/host.cpp"), "-o", str(exe)]
    started = time.monotonic()
    subprocess.run(cmd, check=True, timeout=900)
    duration = time.monotonic() - started
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    return exe, dict(
        compiler=version,
        seconds=duration,
        flags=flags,
        binary=file_hash(exe),
        registry=digest(registry),
        host_source=file_hash(ROOT / "kernels/host.cpp"),
        lane_source=file_hash(ROOT / "kernels/lane.cuh"),
    )


def evaluate(exe, jobs, audit=False):
    requests = []
    jobs = list(jobs)
    for t, key, seed, pattern, reps in jobs:
        if key not in SCHEDULES or type(t) is not Task:
            raise ValueError("out of domain")
        if any(type(x) is not int for x in (seed, pattern, reps)) or not (
            0 <= seed < 2**32 and 0 <= pattern < 5 and 0 <= reps <= 1000
        ):
            raise ValueError("bad run parameters")
        requests.append(
            f"{OPS.index(t.op)} {key} {t.rows} {t.cols} {t.inner} {t.stride} {seed} {pattern} {reps}"
        )
    started = time.monotonic()
    result = subprocess.run(
        [str(exe)], input="\n".join(requests) + "\n", text=True, capture_output=True, timeout=900
    )
    if result.returncode or "runtime error:" in result.stderr or "Sanitizer:" in result.stderr:
        raise RuntimeError(f"host check failed ({result.returncode}) {result.stderr[:1500]}")
    rows = []
    for request, answer in zip(jobs, result.stdout.splitlines(), strict=True):
        t, code, seed, pattern, reps = request
        s = SCHEDULES[code]
        expected = ((OPS.index(t.op) * 512 + s.block) * 16 + s.width) * 2 + s.striped
        row = json.loads(answer)
        if (
            row["dispatch"] != expected
            or row["cells"] != t.rows * t.cols
            or not (
                0 <= row["error_over_bound"] <= 1
                and row["guards"]
                and row["fp32"]
                and row["inputs_intact"]
                and (not audit or row["unique_writes"])
            )
        ):
            raise ValueError("dispatch, safety or precision failure")
        for times in row["timing_us"].values():
            if any(len(samples) != reps for samples in times.values()):
                raise ValueError("incomplete timing block")
        if not reps:
            del row["timing_us"]
        rows.append(
            dict(
                row,
                task=t.id,
                code=code,
                pattern=pattern,
                seed=seed,
                candidate_sha256=sha256(emit(t.op, code).encode()).hexdigest(),
            )
        )
    if not rows:
        raise ValueError("empty evaluation")
    return rows, time.monotonic() - started


def hidden(pairs, seed):
    rng = random.Random(seed)
    for op, code in sorted(set(pairs)):
        for i, (m, n, stride) in enumerate(
            (
                (1, 1, 1),
                (7, 31, 2),
                (5, 257, 3),
                (19, 67, 1),
                (3, 1025, 2),
                (11, 128, 1),
                (17, 513, 3),
            )
        ):
            k = rng.choice([1, 7, 31, 63]) if op in OPS[:2] else 1
            yield Task(op, m, n, k, stride), code, rng.getrandbits(32), i % 5, 0
        for i in range(3):
            k = rng.choice([11, 33, 97]) if op in OPS[:2] else 1
            yield (
                Task(op, rng.randrange(1, 43), rng.randrange(9, 120), k, rng.randrange(1, 4)),
                code,
                rng.getrandbits(32),
                rng.choice([0, 2, 4]),
                0,
            )


def rebuild(pairs, seed, output, *, audit=True, extra=()):
    pairs = sorted(set(pairs))
    with tempfile.TemporaryDirectory(dir=output, ignore_cleanup_errors=True) as tmp:
        exe, build_log = build(pairs, tmp, audit)
        tests, duration = evaluate(exe, [*hidden(pairs, seed), *extra], audit)
    return dict(backend="host-lane", build=build_log, cases=tests, check_seconds=duration)


def smoke(output, reps=41):
    """Select a schedule on a small shape, rebuild it twice, test on an unseen shape."""
    if not 21 <= reps <= 1000:
        raise ValueError("21 to 1000 timing pairs required")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    op = "bias_relu"
    options = ("b64w1p", "b128w2p", "b128w4s", "b256w8p")
    source = Task(op, 127, 1025)
    target = Task(op, 383, 1023)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=output, ignore_cleanup_errors=True) as tmp:
        exe, src_build = build([(op, k) for k in options], tmp)
        search, search_s = evaluate(exe, [(source, k, 2026, 0, 21) for k in options])

    def score(row):
        return compare(row["timing_us"]["kernel"])["generated_us"]

    best = min(search, key=score)["code"]
    audit = rebuild([(op, best)], 8225, output, extra=[(target, best, 841, 0, 0)])
    final = rebuild([(op, best)], 94531, output, audit=False, extra=[(target, best, 842, 0, reps)])
    cost = time.monotonic() - start
    return dict(
        backend="host-lane",
        source=source.id,
        target=target.id,
        proposal=best,
        gpu_action="keep",
        source_build=src_build,
        search=search,
        search_s=search_s,
        audit=audit,
        final=final,
        wall_seconds=cost,
    )


def summarize(smoke_trace):
    from .checks import validate_host_smoke

    validate_host_smoke(smoke_trace)
    if smoke_trace["backend"] != "host-lane":
        raise ValueError("expected host-lane trace")
    final = smoke_trace["final"]["cases"][-1]
    if final["task"] != smoke_trace["target"] or smoke_trace["proposal"] != final["code"]:
        raise ValueError("incorrect target")
    comparisons = {k: compare(t, alpha=0.025) for k, t in final["timing_us"].items()}
    app = comparisons["pipeline"]
    passed = all(c["passes"] for c in comparisons.values())
    return dict(
        backend="host-lane",
        gpu_action="keep",
        schedule=final["code"],
        passed_timing=passed,
        comparisons=comparisons,
        application_payback=payback(
            smoke_trace["wall_seconds"], app["incumbent_us"], app["generated_us"], passed
        ),
    )
