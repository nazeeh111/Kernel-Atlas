"""Flat resource events. Parallel worker use is additive, not elapsed wall time."""

from __future__ import annotations

import math

from .core import read
from .experiment import point
from .simulator import DESIGN


def events(run, receipts):
    policy = run["policy"]

    def bill(
        kind,
        *,
        task="",
        stage=4,
        code="",
        worker=0,
        seconds=0.0,
        failed=False,
        input_tokens=0,
        output=0,
        reasoning=0,
        cpu=0.0,
        receipt="",
    ):
        return dict(
            policy=policy,
            first_checkpoint=stage,
            kind=kind,
            task=task,
            code=code,
            worker=worker,
            failed=failed,
            modeled_gpu_seconds=seconds,
            input_tokens=input_tokens,
            sampled_including_eos=output,
            reasoning_in_sampled=reasoning,
            tokens=input_tokens + output,
            cpu_inference_wall_s=cpu,
            receipt=receipt,
        )

    if run["source_s"]:
        yield bill("source_archive", seconds=run["source_s"])
    for p in run["probes"]:
        if p["setup_s"]:
            yield bill("probe_references", task=p["task"], seconds=p["setup_s"])
        yield bill(
            "probe",
            task=p["task"],
            code=p["code"],
            seconds=p["gpu_seconds"] - p["setup_s"],
            failed=p["failed"],
        )
    for f in run["families"]:
        for call in f["requests"]:
            usage = read(receipts / (call["key"] + ".json"))["usage"]
            yield bill(
                "proposal",
                task=f["op"],
                stage=call["checkpoint"],
                code=call["lead"],
                input_tokens=usage["input"],
                output=usage["output_including_eos"],
                reasoning=usage["reasoning"],
                cpu=call["elapsed_s"],
                receipt=call["key"],
            )
        for task, seconds in f["preparation"].items():
            yield bill("references", task=task, seconds=seconds)
        for t in f["tasks"]:
            for e in t["history"]:
                yield bill(
                    e["action"],
                    task=t["task"],
                    stage=e["round"],
                    worker=e["worker"],
                    code=e["code"],
                    seconds=e["gpu_seconds"],
                    failed=e["failed"],
                )
            for gate in t["confirmations"]:
                yield bill(
                    "confirm_and_score",
                    task=t["task"],
                    stage=gate["checkpoint"],
                    code=gate["code"],
                    seconds=gate["gpu_seconds"],
                )


def ledger(run, receipts):
    rows = list(events(run, receipts))
    for cap in DESIGN["checkpoints"]:
        expected = point(run, cap)
        upto = [e for e in rows if e["first_checkpoint"] <= cap]
        if sum(r["tokens"] for r in upto) != expected["tokens"]:
            raise ValueError("token bill does not balance")
        fee = math.fsum(r["modeled_gpu_seconds"] for r in upto)
        if not math.isclose(
            fee, expected["gpu_seconds"] + expected["source_seconds"], rel_tol=1e-12
        ):
            raise ValueError("worker bill does not balance")
        if sum(r["failed"] for r in upto) != expected["failed"]:
            raise ValueError("missing failed trial")
    return rows
