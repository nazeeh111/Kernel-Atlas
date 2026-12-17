"""Rebuild the application example in isolation and reprice both endpoints."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.analysis import application
from atlas.archive import load_panel
from atlas.checks import equivalent, receipt_check, validate_accounting, verify_cases
from atlas.core import ROOT, Task, emit, file_hash, read, save
from atlas.experiment import SOURCE, flatten
from atlas.freeze import verify
from atlas.host import hidden, rebuild
from atlas.ir import confirm, unit
from atlas.metrics import compare, numeric, payback
from atlas.simulator import DESIGN, Scenario

TASK = Task("bias_relu", 512, 1024)
FILE = ROOT / "examples/bias_relu.cu"
PAIRS = 61


def transfer():
    run = load_panel(ROOT / "traces/test/atlas.json.gz")
    lock = verify()
    if (
        run["kind"] != "simulation"
        or run["device"] != "H100"
        or run["seed"] != DESIGN["target_seed"]
    ):
        raise ValueError("incorrect scenario")
    validate_accounting(run)
    receipt_check(run, ROOT / "traces/test/receipts")
    row = next(r for r in flatten(run, lock["primary"]["checkpoint"]) if r["task"] == TASK.id)
    if not row["accepted"] or FILE.read_text() != emit(TASK.op, row["winner"]):
        raise ValueError("example differs from the frozen search output")
    source = load_panel(SOURCE)
    archive = [
        dict(device=r["device"], source_task=r["task"], ratio=r.get("gain"))
        for r in source["rows"]
        if r["code"] == row["winner"] and r["task"].startswith(TASK.op + "-")
    ]
    if not archive:
        raise ValueError("schedule absent from source")
    sc = Scenario(run["device"], run["seed"], source["calibration"])
    return dict(
        protocol=lock["root"],
        file_sha256=file_hash(FILE),
        code=row["winner"],
        source_observations=archive,
        task=TASK.id,
        simulated_ratio=row["speed"],
        modeled_pipeline=application(run, sc, lock["primary"]["checkpoint"]),
    )


def run(out, llc):
    spec = transfer()
    code = spec["code"]
    pairs = [(TASK.op, code)]
    out.mkdir(parents=True, exist_ok=True)
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        clean = not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision, clean = None, None
    started = time.monotonic()
    # The CPU timings below use the independently compiled, optimized host loop.
    # The CUDA IR replay is a second functional check only.
    audit = rebuild(pairs, 73951, out, extra=[(TASK, code, 2351, 0, 0)])
    ir = confirm(pairs, 73952, out / "ir", [(TASK, code, 2352, 0, 0)], llc)
    timed = rebuild(pairs, 73953, out, audit=False, extra=[(TASK, code, 2353, 0, PAIRS)])
    return dict(
        backend="host-lane",
        gpu_action="keep",
        selection=spec,
        git_head=revision,
        clean_checkout=clean,
        audit=audit,
        device_ir=ir,
        final=timed,
        elapsed_s=time.monotonic() - started,
    )


def summarize(record, *, ptx_path=None):
    if record["backend"] != "host-lane" or record["gpu_action"] != "keep":
        raise ValueError("scope changed")
    spec = transfer()
    equivalent(spec, record["selection"])
    code = spec["code"]
    for i, phase in enumerate(("audit", "device_ir", "final")):
        jobs = [
            *hidden([(TASK.op, code)], 73951 + i),
            (TASK, code, 2351 + i, 0, PAIRS if i == 2 else 0),
        ]
        verify_cases(record[phase]["cases"], jobs, sanitized=phase == "audit")
    device = record["device_ir"]
    ir = device["build"]
    if not (
        device["seed"] == 73952
        and device["backend"] == "host-adapted CUDA IR"
        and ir["engine"] == "clang-cuda-device-ir"
        and ir["unit"] == sha256(unit([(TASK.op, code)]).encode()).hexdigest()
        and ir["sdk_shim"] == file_hash(ROOT / "kernels/frontend.h")
        and ir["kernels"] == 1
        and {"--cuda-device-only", "-ffp-contract=off"}.issubset(ir["flags"])
    ):
        raise ValueError("wrong device compilation")
    if ptx_path is not None and ir.get("ptx") != file_hash(ptx_path):
        raise ValueError("wrong PTX")
    if record["audit"]["build"]["registry"] != record["final"]["build"]["registry"]:
        raise ValueError("changed dispatch registry")
    for stage in ("audit", "final"):
        build = record[stage]["build"]
        if build["host_source"] != file_hash(ROOT / "kernels/host.cpp") or build[
            "lane_source"
        ] != file_hash(ROOT / "kernels/lane.cuh"):
            raise ValueError("wrong source")
    if "-fsanitize=address,undefined" not in record["audit"]["build"]["flags"]:
        raise ValueError("audit missing")
    duration = record["elapsed_s"]
    billed = sum(
        record[x]["check_seconds"] + record[x]["build"]["seconds"] for x in ("audit", "final")
    )
    billed += record["device_ir"]["check_s"] + record["device_ir"]["build"]["build_s"]
    durations = [duration, ir["build_s"], device["check_s"]]
    for phase in ("audit", "final"):
        durations.extend([record[phase]["check_seconds"], record[phase]["build"]["seconds"]])
    if not all(numeric(v) and v > 0 for v in durations) or duration < billed:
        raise ValueError("missing time")
    timing = record["final"]["cases"][-1]["timing_us"]
    if "Accelerate" in record["final"]["build"]["flags"] and any(
        "accelerate" not in timing[x] for x in ("kernel", "pipeline")
    ):
        raise ValueError("missing CPU reference")
    measures = {k: compare(timing[k], alpha=0.025) for k in ("kernel", "pipeline")}
    ok = all(v["passes"] for v in measures.values())
    app = measures["pipeline"]
    repay = payback(duration, app["incumbent_us"], app["generated_us"], ok)
    return dict(
        scope="host transfer and modeled separate-kernel application",
        gpu_action="keep",
        git_head=record["git_head"],
        clean_checkout=record["clean_checkout"],
        task=TASK.id,
        code=code,
        host_timing=measures,
        host_payback=repay,
        modeled_application=spec["modeled_pipeline"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "scratch/one-transfer")
    p.add_argument("--llc", type=Path)
    p.add_argument("--recompute", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.recompute:
        record = read(a.recompute)
    else:
        record = run(a.out, a.llc)
        save(a.out / "raw.json", record)
    ptx = a.recompute.with_name("transfer.ptx") if a.recompute else a.out / "ir/kernels.ptx"
    required = a.recompute and a.recompute.resolve() == (ROOT / "traces/clean/raw.json").resolve()
    summary = summarize(record, ptx_path=ptx if required or ptx.exists() else None)
    save(a.out / "payback.json", summary)
    print("CPU", summary["host_payback"])
    print("Simulation", summary["modeled_application"]["target"])
    print("GPU decision", summary["gpu_action"])
