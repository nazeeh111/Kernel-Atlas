"""Audit the hardware boundary without turning fixtures into device measurements."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from atlas.core import read
from atlas.host import hidden
from physical import development as dev

DEVICE = {"name": "Development fixture", "index": 0, "capability": [8, 6]}


def worker(task, code, seed, index, tool, folder):
    cases = [
        {"task": t.id, "seed": s, "pattern": pat, "error_over_bound": 0.0}
        for t, _, s, pat, _ in hidden([(task.op, code)], seed)
    ]
    cases.append({"task": task.id, "seed": seed, "pattern": 0, "error_over_bound": 0.0})
    row = {
        "device": DEVICE["name"],
        "source": dev.file_hash(dev.FILE),
        "seed": seed,
        "cases": cases,
    }
    if tool:
        row["tool"] = tool
        row["summary"] = "========= " + (
            "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
            if tool == "racecheck"
            else "ERROR SUMMARY: 0 errors"
        )
    else:
        row["dispatch"] = ["atlas_generated"]
        row["timing_us"] = {
            "vendor": [1.05] * 41,
            "compiled": [1.04] * 41,
            "generated": [1.0] * 41,
        }
    return row


class Hardware(TestCase):
    def test_reserved(self):
        for args in [
            (7, 0, "Tesla"),
            (7, 2, "Jetson"),
            (9, 0, "GPU"),
            (8, 0, "Tesla V100"),
            (8, 0, "H100 SXM"),
        ]:
            self.assertTrue(dev.reserved(*args))
        self.assertFalse(dev.reserved(7, 5, "GTX 1650"))

    def test_validation(self):
        def example(ix=4):
            return worker(
                dev.TASK,
                dev.CODE,
                dev.SEEDS[ix],
                0,
                dev.CHECKS[ix] if ix < 4 else None,
                None,
            )

        self.assertTrue(dev.inspect_build(example(), DEVICE, 4)["passes"])
        row = example()
        row["timing_us"]["compiled"] = [1.01] * 41
        self.assertFalse(dev.inspect_build(row, DEVICE, 4)["passes"])
        for change in [
            {"device": "wrong"},
            {"source": "wrong"},
            {"dispatch": ["fallback"]},
            {"cases": []},
            {"timing_us": {"generated": [5]}},
        ]:
            with self.assertRaises(ValueError):
                dev.inspect_build(dict(example(), **change), DEVICE, 4)
        bad = example()
        bad["cases"][2]["error_over_bound"] = float("nan")
        with self.assertRaises(ValueError):
            dev.inspect_build(bad, DEVICE, 4)
        for ix in range(4):
            row = example(ix)
            self.assertIsNone(dev.inspect_build(row, DEVICE, ix))
            row["summary"] += " and one warning"
            with self.assertRaises(ValueError):
                dev.inspect_build(row, DEVICE, ix)

    @patch.object(dev, "inventory", return_value={})
    def test_no_implicit_retry(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def interrupted(*args):
                calls.append(1)
                raise RuntimeError("worker failure")

            with self.assertRaises(RuntimeError):
                dev.evaluate(tmp, discover=lambda: (DEVICE, None), worker=interrupted)
            path = Path(tmp) / "development.json"
            first = path.read_bytes()
            d = read(path)
            self.assertEqual(d["workers"][0]["status"], "failed")
            self.assertEqual(d["deployment"], "keep")
            with self.assertRaises(FileExistsError):
                dev.evaluate(tmp, discover=lambda: (DEVICE, None), worker=interrupted)
            self.assertEqual(len(calls), 1)
            self.assertEqual(path.read_bytes(), first)

    @patch.object(dev, "inventory", return_value={})
    def test_fixture_never_deploys(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            d = dev.evaluate(tmp, discover=lambda: (DEVICE, None), worker=worker)
            self.assertEqual(d["deployment"], "keep")
            self.assertTrue(d["passed_margin"])
            self.assertEqual(len(d["workers"]), 6)
            self.assertFalse(d["savings_verified"])
            self.assertIsNone(d["allocation_gpu_hours"])
        with tempfile.TemporaryDirectory() as tmp:

            def never(*a):
                self.fail("attempted reserved launch")

            d = dev.evaluate(
                tmp,
                discover=lambda: (dict(DEVICE, capability=[9, 0]), None),
                worker=never,
            )
            self.assertEqual(d["workers"], [])
            self.assertEqual(d["status"], "unavailable")
