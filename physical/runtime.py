"""Public study entry point for a single GPU inference task.

A guard around the frozen search. The wrapper accepts only a live result, never
a file or an offline score. An allocation bill is outside this local API.
"""

from __future__ import annotations

import math
import re
import statistics as st
import time
from hashlib import sha256

from atlas import cuda
from atlas.archive import load_panel
from atlas.core import ROOT, SCHEDULES, Task, emit
from atlas.experiment import SOURCE
from atlas.host import hidden
from atlas.metrics import compare, numeric, payback, positive
from atlas.policy import Atlas, Device, Label, Prior, arms
from atlas.search import probe_plan
from atlas.simulator import source_labels

from .development import CHECKS, inspect_device, reserved


def timings(record, rounds, *, existing):
    keys = {"vendor", "compiled", "generated"}
    if existing:
        keys.add("existing")
    if set(record) != keys or any(len(positive(t)) != rounds for t in record.values()):
        raise ValueError("timing coverage")
    old = min(st.median(t) for k, t in record.items() if k != "generated")
    ratio = old / st.median(record["generated"])
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("invalid comparison")
    return ratio


def dispatched(names):
    if (
        not isinstance(names, list)
        or len(names) != 1
        or not re.fullmatch(r"(?:void )?atlas_generated(?:\(.*\))?", names[0])
    ):
        raise ValueError("wrong CUDA dispatch")


def verify_worker(task, code, seed, proof, name, tool):
    source = sha256(emit(task.op, code).encode()).hexdigest()
    if proof["device"] != name or proof["source"] != source or proof["seed"] != seed:
        raise ValueError("worker identity")
    expected = [(t.id, s, p) for t, _, s, p, _ in hidden([(task.op, code)], seed)]
    expected.append((task.id, seed, 0))
    for (tid, s, p), row in zip(expected, proof["cases"], strict=True):
        error = row["error_over_bound"]
        if (
            (row["task"], row["seed"], row["pattern"]) != (tid, s, p)
            or not numeric(error)
            or not 0 <= error <= 1
        ):
            raise ValueError("worker case")
    if tool:
        clean = (
            r"RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)"
            if tool == "racecheck"
            else "ERROR SUMMARY: 0 errors"
        )
        if proof["tool"] != tool or not re.fullmatch(
            r"=+\s+" + clean, proof["summary"]
        ):
            raise ValueError("unclean sanitizer evidence")
        return None
    dispatched(proof["dispatch"])
    timings(proof["timing_us"], 41, existing=False)
    return compare(proof["timing_us"], alpha=0.025, require_vendor=True)


def audit(task, cap, device, result, sources=None):
    """Check the evidence produced in this process. Returns data only."""
    log = result.trace
    if (
        result.status != "generated"
        or log["backend"] != "cuda"
        or log["task"] != task.record()
    ):
        raise ValueError("not a live result")
    name = device["name"]
    if reserved(*device["capability"], name):
        raise ValueError("reserved architecture")
    if (
        log["device"]["name"] != name
        or log["torch"] != device["torch"]
        or log["cupy"] != device["cupy"]
        or type(log["tokens"]) is not int
        or log["tokens"] != 0
    ):
        raise ValueError("runtime identity")
    code = log["schedule"]
    if (
        result.source != emit(task.op, code)
        or not callable(result.implementation)
        or log["candidate_sha256"] != sha256(result.source.encode()).hexdigest()
    ):
        raise ValueError("changed candidate")
    if sources is None:
        sources = source_labels(load_panel(SOURCE))
    prior = Prior(sources, Device(**log["device"]))
    expected = [(t, a) for t, a in probe_plan(prior, "atlas") if t.id != task.id]
    labels = []
    for (t, arm), r in zip(expected, log["probes"], strict=True):
        if (r["task"], r["code"]) != (t.id, arm.code):
            raise ValueError("invalid probe")
        ratio = timings(r["timing_us"], 7, existing=False)
        labels.append(Label(arm, math.log(ratio)))
    policy = Atlas(prior, labels)
    history = []
    variants = arms(task)
    ratios = {}
    if not 1 <= len(log["attempts"]) <= cap:
        raise ValueError("search cap")
    for row in log["attempts"]:
        chosen = policy.decide(variants, history)
        if (
            not chosen.arm
            or (row["code"], row["action"]) != (chosen.arm.code, chosen.action)
            or row["code"] in ratios
        ):
            raise ValueError("unreproducible search history")
        ratios[row["code"]] = timings(row["timing_us"], 7, existing=True)
        history.append(Label(chosen.arm, math.log(ratios[row["code"]])))
    if len(history) < cap:
        stop = policy.decide(variants, history)
        if stop.arm is not None or log.get("stop") != stop.reason:
            raise ValueError("unaccounted early termination")
    if max(ratios, key=lambda k: math.log(ratios[k])) != code or ratios[code] < 1.03:
        raise ValueError("wrong winner")
    charges = [r["wall_s"] for r in log["probes"] + log["attempts"]]
    if (
        not all(numeric(s) and s > 0 for s in charges + [log["wall_s"]])
        or math.fsum(charges) > log["wall_s"]
    ):
        raise ValueError("missing work")
    for j, (tool, proof) in enumerate(zip(CHECKS[:4], log["sanitizers"], strict=True)):
        verify_worker(task, code, 7001 + j, proof, name, tool)
    independent = verify_worker(task, code, 9001, log["independent"], name, None)
    dispatched(log["dispatch"])
    timings(log["timing_us"], 41, existing=True)
    final = compare(log["timing_us"], alpha=0.025, require_vendor=True)
    if (
        not independent["passes"]
        or not final["passes"]
        or final["incumbent_us"] <= final["generated_us"]
    ):
        raise ValueError("no confirmed advantage")
    return {"independent": independent, "local": final}


def optimize(task, existing, *, sources=None, cap=8, scratch=ROOT / "scratch"):
    """Run a live search or return the exact incumbent callable on missing evidence."""
    if not isinstance(task, Task) or not callable(existing):
        raise TypeError("provide a Task and a callable")
    if type(cap) is not int or not 1 <= cap <= len(SCHEDULES):
        raise ValueError("invalid search cap")
    start = time.monotonic()
    evidence = {
        "task": task.record(),
        "allocation_gpu_hours": None,
        "gpu_savings_verified": False,
        "scope": "live single-task search",
        "model_tokens": 0,
    }

    def keep(reason):
        evidence.update(reason=reason, wall_s=time.monotonic() - start)
        return cuda.Result(existing, "keep", evidence)

    try:
        device, why = inspect_device()
        if not device:
            return keep(why)
        if reserved(*device["capability"], device["name"]):
            return keep("reserved physical architecture")
        evidence["device"] = device
        if sources is not None:
            sources = {key: tuple(points) for key, points in sources.items()}
        result = cuda.optimize(
            task, existing, sources=sources, cap=cap, scratch=scratch
        )
        evidence["search"] = result.trace
        if result.status != "generated":
            return keep(result.trace.get("reason", "no accepted candidate"))
        if result.implementation is existing:
            return keep("unchanged callable")
        checked = audit(task, cap, device, result, sources)
        evidence["checks"] = checked
        evidence["wall_s"] = time.monotonic() - start
        gate = checked["local"]
        evidence["kernel_only_break_even"] = payback(
            evidence["wall_s"], gate["incumbent_us"], gate["generated_us"]
        )
        return cuda.Result(result.implementation, "generated", evidence, result.source)
    except Exception as error:  # noqa: BLE001 - optional runtime and driver failures must preserve the incumbent
        return keep("unverified search (" + type(error).__name__ + ")")
