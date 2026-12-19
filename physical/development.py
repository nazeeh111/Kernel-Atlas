"""Rebuild and time one transferred kernel against eager and compiled CUDA.

Only the fixed, repository-owned example can be run. This is a development
comparison, not a release mechanism. Never test either held-out family here.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

from atlas import cuda
from atlas.core import digest, file_hash, save
from atlas.host import hidden
from atlas.metrics import compare, numeric
from scripts.inventory import inventory
from scripts.transfer import FILE, TASK, transfer

CHECKS = ("memcheck", "racecheck", "initcheck", "synccheck", "build_a", "build_b")
SEEDS = (740181, 740189, 740203, 740219, 740227, 740237)
LABEL = "development only"
CODE = "b256w4s"


def reserved(major, minor, name):
    # Turing 7.5 and Ada 8.9 are development devices.
    return (
        (major == 7 and minor != 5)
        or major == 9
        or bool(
            re.search(
                r"\b(?:V100\w*|GV100|Volta|H100\w*|H200\w*|GH200|Hopper|Xavier)\b|Titan V\b",
                name,
                re.IGNORECASE,
            )
        )
    )


def inspect_device():
    if not shutil.which("compute-sanitizer"):
        return None, "missing compute-sanitizer"
    import cupy as cp
    import torch

    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.device_count() != 1
    ):
        return None, "one visible CUDA device required"
    device = torch.cuda.current_device()
    name = torch.cuda.get_device_name(device)
    cc = torch.cuda.get_device_capability(device)
    if reserved(*cc, name):
        return None, "reserved physical architecture"
    if (
        torch.get_float32_matmul_precision() != "highest"
        or torch.backends.cuda.matmul.allow_tf32
    ):
        return None, "full FP32 required"
    return {
        "name": name,
        "index": device,
        "capability": list(cc),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "cupy": cp.__version__,
        "driver": cp.cuda.runtime.driverGetVersion(),
    }, None


def inspect_build(proof, device, step):
    """Reconstruct hidden-case identities, dispatch and bounds from worker outputs."""
    expected = [
        (t.id, seed, pat)
        for t, _, seed, pat, _ in hidden([(TASK.op, CODE)], SEEDS[step])
    ]
    expected.append((TASK.id, SEEDS[step], 0))
    actual = [(r["task"], r["seed"], r["pattern"]) for r in proof["cases"]]
    if (
        proof["device"] != device["name"]
        or proof["source"] != file_hash(FILE)
        or proof["seed"] != SEEDS[step]
        or actual != expected
        or any(
            not numeric(r["error_over_bound"]) or not 0 <= r["error_over_bound"] <= 1
            for r in proof["cases"]
        )
    ):
        raise ValueError("wrong device, source, test case or error")
    if step < 4:
        tool = CHECKS[step]
        pattern = (
            r"RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)"
            if tool == "racecheck"
            else r"ERROR SUMMARY: 0 errors"
        )
        if proof["tool"] != tool or not re.fullmatch(
            r"=+\s+" + pattern, proof["summary"]
        ):
            raise ValueError("unclean or missing sanitizer report")
        return None
    names = proof["dispatch"]
    if len(names) != 1 or not re.fullmatch(
        r"(?:void )?atlas_generated(?:\(.*\))?", names[0]
    ):
        raise ValueError("wrong generated CUDA dispatch")
    times = proof["timing_us"]
    if (
        set(times) != {"vendor", "compiled", "generated"}
        or len(times["generated"]) != 41
    ):
        raise ValueError("incomplete synchronized comparisons")
    return compare(times, alpha=0.025, margin=1.03, require_vendor=True)


def evaluate(folder, *, discover=inspect_device, worker=cuda.fresh):
    """One result per directory. A failed or interrupted launch is never retried implicitly."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "development.json"
    if file.exists():
        raise FileExistsError(
            "inspect the existing development record, use a fresh directory to rerun"
        )
    source = transfer()
    if source["code"] != CODE or source["file_sha256"] != file_hash(FILE):
        raise ValueError("candidate no longer matches the registered transfer")
    report = {
        "scope": LABEL,
        "deployment": "keep",
        "task": TASK.record(),
        "code": CODE,
        "source": file_hash(FILE),
        "protocol": source["protocol"],
        "inventory": inventory(),
        "status": "preflight",
        "model_tokens": 0,
        "allocation_gpu_hours": None,
        "workers": [],
        "passed_margin": None,
        "savings_verified": False,
    }
    started = time.monotonic()

    def checkpoint():
        report["host_elapsed_s"] = time.monotonic() - started
        save(file, report)

    # Exclusive creation prevents a concurrent run from replacing any evidence.
    file.touch(exist_ok=False)
    checkpoint()
    try:
        device, reason = discover()
        if not device:
            report.update(status="unavailable", reason=reason)
            return report
        if reserved(*device["capability"], device["name"]):
            report.update(status="unavailable", reason="reserved physical architecture")
            return report
        report.update(device=device, status="in_progress")
        bounds = []
        for index, stage in enumerate(CHECKS):
            event = {"stage": stage, "seed": SEEDS[index], "status": "pending"}
            report["workers"].append(event)
            checkpoint()
            before = time.monotonic()
            try:
                tool = stage if index < 4 else None
                proof = worker(TASK, CODE, SEEDS[index], device["index"], tool, folder)
                event.update(proof=proof, sha256=digest(proof))
                gate = inspect_build(proof, device, index)
                if gate:
                    event["comparison"] = gate
                    bounds.append(gate["passes"])
                event["status"] = "checked"
            finally:
                event["host_elapsed_s"] = time.monotonic() - before
                checkpoint()
        report.update(status="compared", passed_margin=len(bounds) == 2 and all(bounds))
    except Exception as exc:
        # Keep runtime paths, environment and compiler diagnostics out of the public trace.
        report.update(status="failed", reason=type(exc).__name__)
        if report["workers"] and report["workers"][-1]["status"] == "pending":
            report["workers"][-1]["status"] = "failed"
        raise
    finally:
        checkpoint()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    result = evaluate(parser.parse_args().out)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("inventory", "workers")},
            indent=2,
        )
    )
    if result["status"] != "compared":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
