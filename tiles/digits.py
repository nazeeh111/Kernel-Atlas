"""Rebuild a real-input squared-distance application and audit payback offline."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import statistics as st
import subprocess
import time
from pathlib import Path

from atlas.core import ROOT, digest, file_hash, read, save
from atlas.metrics import compare, numeric, payback, quantile

from .generate import HERE, emit, select
from .verify import EXAMPLES

DATA = ROOT / "examples/digits/inputs.csv"
INPUT_SHA = "ed9a969793b8f9b3f1a755379932069dd2ab44bfb3c38530620e19cdedf63a82"
METHODS = ("scalar", "compiled", "generated", "accelerate")
SEEDS = (412407, 412503, 412605)


def inputs():
    if file_hash(DATA) != INPUT_SHA:
        raise ValueError("different input subset")
    rows = [list(map(int, s.split(","))) for s in DATA.read_text().splitlines()]
    if len(rows) != 320 or any(
        len(r) != 65 or any(not 0 <= x <= 16 for x in r[:64]) or not 0 <= r[-1] <= 9
        for r in rows
    ):
        raise ValueError("input contract")
    return rows


def oracle(data):
    refs = data[:193]
    queries = data[193:]
    ids = []
    for row in queries:
        distances = [
            sum((x - y) ** 2 for x, y in zip(row[:64], r[:64], strict=True))
            for r in refs
        ]
        ids.append(distances.index(min(distances)))
    return ids, sum(refs[j][-1] == q[-1] for j, q in zip(ids, queries, strict=True))


def flags(audit, darwin):
    args = ["-std=c++17", "-ffp-contract=off", "-fno-fast-math"]
    args += (
        ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
        if audit
        else ["-O3"]
    )
    if darwin:
        args += ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
    return args


def identity():
    tile, s = select()
    if emit("distance", tile) != (EXAMPLES / "distance.cu").read_text():
        raise ValueError("wrong transferred program")
    return {
        "binary_input": INPUT_SHA,
        "source_archive": s["source_sha256"],
        "source_index": s["index"],
        "candidate": file_hash(EXAMPLES / "distance.cu"),
        "program": file_hash(HERE / "digits.cpp"),
        "driver": file_hash(HERE / "digits.py"),
        "generator": file_hash(HERE / "generate.py"),
    }


def run(out):
    if out.exists() and any(out.iterdir()):
        raise ValueError(
            "inspect existing checkpoints before using a new trial directory"
        )
    out.mkdir(parents=True, exist_ok=True)

    def git(*a):
        return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()

    clean = not git("status", "--porcelain")
    record = {
        "revision": git("rev-parse", "HEAD"),
        "clean": clean,
        "system": platform.system(),
        "compiler": subprocess.check_output(
            ["clang++", "--version"], text=True
        ).splitlines()[0],
        "builds": [],
        "model_tokens": 0,
        "allocation_gpu_hours": None,
        "hardware_action": "keep",
    }
    start = time.monotonic()
    record["identity"] = identity()
    rows = inputs()
    text = "\n".join(" ".join(map(str, r)) for r in rows) + "\n"
    record["setup_s"] = time.monotonic() - start
    for index, seed in enumerate(SEEDS):
        audit = index == 0
        d = out / str(index)
        d.mkdir()
        stage = {
            "seed": seed,
            "flags": flags(audit, record["system"] == "Darwin"),
            "status": "building",
        }
        record["builds"].append(stage)
        save(out / "progress.json", record)
        begin = time.monotonic()
        try:
            subprocess.run(
                [
                    "clang++",
                    *stage["flags"],
                    "-I",
                    str(EXAMPLES),
                    str(HERE / "digits.cpp"),
                    "-o",
                    "predict",
                ],
                cwd=d,
                check=True,
                timeout=900,
            )
            stage.update(
                build_s=time.monotonic() - begin,
                binary=file_hash(d / "predict"),
                status="executing",
            )
            save(out / "progress.json", record)
            ts = time.monotonic()
            obs = subprocess.run(
                ["./predict", "0" if audit else "41", str(seed)],
                input=text,
                text=True,
                capture_output=True,
                cwd=d,
                check=True,
                timeout=1200,
                env=dict(
                    os.environ,
                    VECLIB_MAXIMUM_THREADS="1",
                    ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
                    UBSAN_OPTIONS="halt_on_error=1",
                ),
            )
            stage.update(
                execution_s=time.monotonic() - ts,
                observations=json.loads(obs.stdout),
                status="verified",
            )
        except BaseException:
            stage.update(
                elapsed_at_failure_s=time.monotonic() - begin,
                status="failed_or_interrupted",
            )
            raise
        finally:
            save(out / "progress.json", record)
        print(
            "Checked",
            stage["observations"]["verified_calls"],
            "calls in build",
            index,
            flush=True,
        )
    record["campaign_s"] = time.monotonic() - start
    record["digest"] = digest(record)
    save(out / "raw.json", record)
    return record


def uncertainty(blocks):
    # Paired circular bootstrap with five-round blocks and incumbent reselection.
    rng = random.Random(504103)
    ratios = []
    for _ in range(2000):
        ids = []
        for b in range(2):
            order = []
            while len(order) < 41:
                i = rng.randrange(41)
                order.extend((i + j) % 41 for j in range(5))
            ids.extend((b, j) for j in order[:41])
        medians = {m: st.median(blocks[b][m][j] for b, j in ids) for m in blocks[0]}
        a = medians.pop("generated")
        ratios.append(min(medians.values()) / a)
    return [quantile(ratios, q) for q in (0.025, 0.975)]


def report(data):
    if (
        digest({k: v for k, v in data.items() if k != "digest"}) != data["digest"]
        or data["identity"] != identity()
        or data["hardware_action"] != "keep"
        or data["allocation_gpu_hours"] is not None
        or data["model_tokens"] != 0
    ):
        raise ValueError("source, bill or evidence changed")
    darwin = data["system"] == "Darwin"
    names = METHODS if darwin else METHODS[:-1]
    truth, n = oracle(inputs())
    blocks = []
    gates = []
    checked = 0
    costs = [data["setup_s"]]
    for i, (s, seed) in enumerate(zip(data["builds"], SEEDS, strict=True)):
        obs = s["observations"]
        count = 41 if i else 0
        if (
            s["status"] != "verified"
            or s["seed"] != seed
            or s["flags"] != flags(i == 0, darwin)
            or obs["neighbors"] != truth
            or obs["correct_labels"] != n
            or len(obs["rounds"]) != count
            or obs["verified_calls"] != (6 + count) * len(names)
        ):
            raise ValueError("incomplete or invalid application check")
        checked += obs["verified_calls"]
        costs.extend([s["build_s"], s["execution_s"]])
        if not i:
            continue
        samples = {name: [] for name in names}
        for trial in obs["rounds"]:
            if sorted(r[0] for r in trial) != list(range(len(names))):
                raise ValueError("duplicate or missing method")
            for k, value in trial:
                if type(k) is not int or not numeric(value) or value <= 0:
                    raise ValueError("invalid duration")
                samples[names[k]].append(value)
        if sum(map(sum, samples.values())) > s["execution_s"] * 1e6:
            raise ValueError("insufficient time charged")
        blocks.append(samples)
        gates.append(compare(samples, alpha=0.025))
    if (
        any(not numeric(s) or s <= 0 for s in costs)
        or not numeric(data["campaign_s"])
        or data["campaign_s"] < math.fsum(costs)
    ):
        raise ValueError("incomplete campaign charge")
    both = {name: blocks[0][name] + blocks[1][name] for name in names}
    pooled = compare(both)
    lower, upper = uncertainty(blocks)
    accepted = all(g["passes"] for g in gates) and lower >= 1.03
    return {
        "scope": "host nearest-neighbor diagnostic, existing source archive",
        "eligible": accepted,
        "correct_labels": n,
        "queries": 127,
        "checked_calls": checked,
        "checked_distances": checked * 127 * 193,
        "fresh_builds": gates,
        "pooled": pooled,
        "paired_block_interval": [lower, upper],
        "host_payback": payback(
            data["campaign_s"], pooled["incumbent_us"], pooled["generated_us"], accepted
        ),
        "gpu_hours": None,
        "gpu_action": "keep",
        "kernel": data["identity"]["candidate"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recompute", type=Path)
    a = p.parse_args()
    raw = read(a.recompute) if a.recompute else run(a.out.resolve())
    metrics = report(raw)
    save(a.out / "payback.json", metrics)
    print("Host payback", metrics["host_payback"], "GPU action", metrics["gpu_action"])
