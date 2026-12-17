"""Run the four-stage graph on the CPU and separately reprice the simulation."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.checks import equivalent
from atlas.core import ROOT, emit, file_hash, read, save
from atlas.metrics import compare, numeric, payback
from scripts.transfer import transfer

EXAMPLES = ROOT / "examples"
SOURCE = EXAMPLES / "application.cpp"
SEEDS = (65123, 31279, 22943)
PAIRS = 41


def identity():
    decision = transfer()
    stages = decision["modeled_pipeline"]["steps"]
    if [s["selected"] for s in stages] != ["incumbent", "incumbent", "b256w4s", "b256w8s"]:
        raise ValueError("changed graph")
    sources = {SOURCE.name: file_hash(SOURCE)}
    for item, op in zip(stages[2:], ("bias_relu", "silu_gate"), strict=True):
        file = EXAMPLES / (op + ".cu")
        if item["task"] != op + "-512x1024x1-s1" or file.read_text() != emit(op, item["selected"]):
            raise ValueError("graph does not use the committed program")
        sources[file.name] = file_hash(file)
    return dict(
        sources=sources, protocol=decision["protocol"], projection=decision["modeled_pipeline"]
    )


def flags(audit, darwin):
    options = ["-std=c++17", "-ffp-contract=off", "-fno-fast-math"]
    if audit:
        options += [
            "-O1",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer",
        ]
    else:
        options += ["-O3"]
    if darwin:
        options += ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
    return options


def provenance():
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        clean = not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, None
    return revision, clean


def build(compiler, seed, audit, darwin, work):
    options = flags(audit, darwin)
    with tempfile.TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as d:
        binary = Path(d) / "graph"
        start = time.monotonic()
        subprocess.run(
            [compiler, *options, str(SOURCE), "-o", str(binary)], check=True, timeout=1800
        )
        elapsed = time.monotonic() - start
        digest = file_hash(binary)
        env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1")
        start = time.monotonic()
        sample = subprocess.run(
            [str(binary), str(seed), str(0 if audit else PAIRS)],
            timeout=1800,
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        tested = time.monotonic() - start
        if "runtime error:" in sample.stderr or "Sanitizer:" in sample.stderr:
            raise RuntimeError("sanitizer diagnostic")
        return dict(
            compile_s=elapsed,
            execute_s=tested,
            binary=digest,
            flags=options,
            data=json.loads(sample.stdout),
        )


def run(out):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("a C++17 compiler is required")
    out.mkdir(exist_ok=True, parents=True)
    signed = identity()
    head, clean = provenance()
    darwin = platform.system() == "Darwin"
    name = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    record = dict(
        kind="end-to-end CPU graph",
        identity=signed,
        os=platform.system(),
        cpu_arch=platform.machine(),
        compiler=name,
        git_head=head,
        clean_checkout=clean,
        requested_veclib_threads=1,
        builds=[],
    )
    # Save each completed build so that any interruption preserves its actual cost.
    for index, seed in enumerate(SEEDS):
        checkpoint = out / f"build-{index}.json"
        if checkpoint.exists():
            previous = read(checkpoint)
            equivalent({k: v for k, v in record.items() if k != "builds"}, previous["context"])
            product = previous["product"]
        else:
            product = build(compiler, seed, index == 0, darwin, out)
            save(
                checkpoint,
                dict(context={k: v for k, v in record.items() if k != "builds"}, product=product),
            )
        record["builds"].append(product)
        print(index, "checked", product["data"]["cells"], "cells", flush=True)
    return record


def summarize(record):
    equivalent(identity(), record["identity"])
    if record["kind"] != "end-to-end CPU graph" or record["requested_veclib_threads"] != 1:
        raise ValueError("wrong execution scope")
    darwin = record["os"] == "Darwin"
    methods = {"generated", "compiled", "fused"}
    if darwin:
        methods.add("accelerate")
    totals = {name: [] for name in sorted(methods)}
    comparisons = []
    cost = 0
    worst = 0
    for i, (product, seed) in enumerate(zip(record["builds"], SEEDS, strict=True)):
        data = product["data"]
        if product["flags"] != flags(i == 0, darwin) or data["seed"] != seed:
            raise ValueError("build identity")
        for key in ("compile_s", "execute_s"):
            elapsed = product[key]
            if not numeric(elapsed) or elapsed <= 0:
                raise ValueError("missing cost")
            cost += elapsed
        if data["cells"] != 512 * 1024 or data["inputs_intact"] is not True:
            raise ValueError("graph contract violation")
        err = data["error_over_bound"]
        if set(err) != methods or any(not numeric(x) or not 0 <= x <= 1 for x in err.values()):
            raise ValueError("incomplete or incorrect graph")
        worst = max(worst, max(err.values()))
        if len(data["rounds"]) != (0 if i == 0 else PAIRS):
            raise ValueError("wrong sample count")
        if i:
            batch = {name: [] for name in totals}
            for row in data["rounds"]:
                if len(row) != len(methods) or set(dict(row)) != methods:
                    raise ValueError("not a complete randomized round")
                for label, value in row:
                    batch[label].append(value)
                    totals[label].append(value)
            comparisons.append(compare(batch, alpha=0.025))
    summary = compare(totals)
    ok = all(v["passes"] for v in comparisons) and summary["passes"]
    repayment = payback(cost, summary["incumbent_us"], summary["generated_us"], ok)
    projection = record["identity"]["projection"]
    projected = payback(
        projection["target"]["upfront_s"], projection["before_us"], projection["after_us"]
    )
    equivalent(projected, projection["target"])
    if not math.isclose(sum(t["after_us"] for t in projection["steps"]), projection["after_us"]):
        raise ValueError("missing application stage")
    return dict(
        git_head=record["git_head"],
        clean_checkout=record["clean_checkout"],
        scope="CPU timings with a separate four-launch simulation projection",
        host_payback_boundary="CPU compilation and testing only",
        max_initial_error_fraction=worst,
        replicates=comparisons,
        pooled=summary,
        both_builds_and_pool=ok,
        cpu_payback=repayment,
        simulated_target_payback=projected,
        gpu_action="keep",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recompute", type=Path)
    args = p.parse_args()
    if args.recompute:
        raw = read(args.recompute)
    else:
        raw = run(args.out)
        save(args.out / "raw.json", raw)
    result = summarize(raw)
    save(args.out / "payback.json", result)
    print("Host", result["cpu_payback"])
    print("Simulation", result["simulated_target_payback"])
