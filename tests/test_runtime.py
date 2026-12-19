"""Synthetic evidence tests for the in-process guard. No CUDA timing claims."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from atlas.core import Task, emit
from atlas.policy import Atlas, Device, Label, Prior, arms
from atlas.search import probe_plan
from physical import runtime as live

TASK = Task("bias_relu", 512, 1024)
DEVICE = Device("fixture", "NVIDIA", 600.0, 18.0, 32)
CONFIG = {
    "index": 0,
    "name": DEVICE.name,
    "capability": [8, 6],
    "torch": "fixture",
    "cupy": "fixture",
}


def old(x, y):
    return max(0.0, x + y)


def timings(n, existing):
    t = {"vendor": [1.11] * n, "compiled": [1.08] * n, "generated": [1.0] * n}
    if existing:
        t["existing"] = [1.07] * n
    return t


def make_record():
    prior = Prior({}, DEVICE)
    plan = [(t, a) for t, a in probe_plan(prior, "atlas") if t.id != TASK.id]
    labels = [Label(a, math.log(1.08)) for _, a in plan]
    move = Atlas(prior, labels).decide(arms(TASK), [])
    code = move.arm.code
    source = emit(TASK.op, code)
    sha = sha256(source.encode()).hexdigest()

    def proof(seed, tool=None):
        cases = [
            {"task": t.id, "seed": s, "pattern": p, "error_over_bound": 0.0}
            for t, _, s, p, _ in live.hidden([(TASK.op, code)], seed)
        ]
        cases.append(
            {"task": TASK.id, "seed": seed, "pattern": 0, "error_over_bound": 0.0}
        )
        row = {"cases": cases, "source": sha, "device": DEVICE.name, "seed": seed}
        if tool:
            line = (
                "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                if tool == "racecheck"
                else "ERROR SUMMARY: 0 errors"
            )
            row.update(tool=tool, summary="========= " + line)
        else:
            row.update(dispatch=["atlas_generated"], timing_us=timings(41, False))
        return row

    trace = {
        "device": asdict(DEVICE),
        "torch": "fixture",
        "cupy": "fixture",
        "task": TASK.record(),
        "backend": "cuda",
        "wall_s": 17.0,
        "schedule": code,
        "candidate_sha256": sha,
        "tokens": 0,
        "probes": [
            {
                "task": t.id,
                "code": a.code,
                "timing_us": timings(7, False),
                "wall_s": 1.0,
            }
            for t, a in plan
        ],
        "attempts": [
            {
                "code": code,
                "action": move.action,
                "timing_us": timings(7, True),
                "wall_s": 1.0,
            }
        ],
        "timing_us": timings(41, True),
        "dispatch": ["atlas_generated"],
        "independent": proof(9001),
        "sanitizers": [proof(7001 + j, t) for j, t in enumerate(live.CHECKS[:4])],
    }
    return live.cuda.Result(lambda x, y: max(0.0, x + y), "generated", trace, source)


class Guard(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = make_record()

    def test_no_worker_on_holdout_or_missing_tool(self):
        with patch.object(live.cuda, "optimize") as run:
            for device in (
                None,
                CONFIG | {"capability": [7, 0]},
                CONFIG | {"capability": [9, 0]},
                CONFIG | {"name": "Tesla V100"},
            ):
                with patch.object(
                    live, "inspect_device", return_value=(device, "unavailable")
                ):
                    result = live.optimize(TASK, old)
                    self.assertIs(result.implementation, old)
                    self.assertEqual(result.status, "keep")
                    self.assertIsNone(result.source)
                    self.assertIsNone(result.trace["allocation_gpu_hours"])
            run.assert_not_called()

    def test_independent_criteria_and_negative_controls(self):
        checked = live.audit(TASK, 1, CONFIG, self.record, {})
        self.assertTrue(checked["local"]["passes"])
        with self.assertRaises(ValueError):
            live.audit(TASK, 2, CONFIG, self.record, {})
        for key in (
            "bad_code",
            "no_probe",
            "warning",
            "hidden",
            "wrong_program",
            "bad_source",
            "short",
            "clock",
            "missing",
            "uncompetitive",
            "tokens",
            "ambiguous",
        ):
            with self.subTest(key=key):
                result = copy.deepcopy(self.record)
                log = result.trace
                if key == "bad_code":
                    log["attempts"][0]["action"] = "else"
                elif key == "no_probe":
                    log["probes"].pop()
                elif key == "warning":
                    log["sanitizers"][1]["summary"] += " plus a warning"
                elif key == "hidden":
                    log["independent"]["cases"][-2]["pattern"] = 9
                elif key == "wrong_program":
                    log["independent"]["source"] = "0" * 64
                elif key == "bad_source":
                    result.source += " "
                elif key == "short":
                    log["independent"]["timing_us"]["generated"].pop()
                elif key == "clock":
                    log["wall_s"] = 0
                elif key == "missing":
                    log["timing_us"].pop("compiled")
                elif key == "uncompetitive":
                    log["timing_us"]["existing"] = [0.98] * 41
                elif key == "tokens":
                    log["tokens"] = None
                else:
                    log["dispatch"].append("torch_eager")
                with self.assertRaises(ValueError):
                    live.audit(TASK, 1, CONFIG, result, {})
                with (
                    patch.object(live, "inspect_device", return_value=(CONFIG, None)),
                    patch.object(live.cuda, "optimize", return_value=result),
                ):
                    rejected = live.optimize(TASK, old, cap=1, sources={})
                    self.assertIs(rejected.implementation, old)
                    self.assertFalse(rejected.trace["gpu_savings_verified"])

    def test_local_positive_and_failed_invocations(self):
        with patch.object(live, "inspect_device", return_value=(CONFIG, None)):
            with patch.object(live.cuda, "optimize", return_value=self.record):
                result = live.optimize(TASK, old, cap=1, sources={})
                self.assertEqual(result.status, "generated")
                self.assertEqual(result.implementation(-1, 3), old(-1, 3))
                self.assertFalse(result.trace["gpu_savings_verified"])
            with patch.object(
                live.cuda, "optimize", side_effect=RuntimeError("worker")
            ):
                self.assertIs(live.optimize(TASK, old).implementation, old)
