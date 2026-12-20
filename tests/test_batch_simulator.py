"""The public simulator must agree with the complete stored discovery path."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from atlas.archive import DEVICES, load_panel
from atlas.checks import equivalent
from atlas.core import ROOT, digest
from crossed import frame, optimizer


class DeviceSimulation(unittest.TestCase):
    def test_rerun_open_ada_descriptor(self):
        profile, seed = frame.DRAWS[12]
        device = optimizer.parse(ROOT / "examples/ada-device.json")
        self.assertEqual(profile, "RTX 4090")
        _, target, _ = frame.locate(profile, seed, "budgeted")
        known = load_panel(target)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp) / "sim"
            saved = dict(DEVICES)
            meta, rows = optimizer.generate(device, seed, folder)
            self.assertEqual(DEVICES, saved)
            self.assertEqual(len(rows), 72)
            self.assertEqual(meta["gpu_action"], "keep")
            self.assertIsNone(meta["physical_allocation_hours"])
            self.assertEqual(
                sum(meta["checkpoints"]["16"]["actions"].values()),
                meta["checkpoints"]["16"]["attempts"],
            )
            self.assertEqual(
                meta["trajectory_sha256"], digest(load_panel(folder / "trace.json.gz"))
            )
            equivalent(known["run"], load_panel(folder / "trace.json.gz"))
            for c in frame.CAPS:
                r = meta["checkpoints"][str(c)]
                self.assertEqual(r["accepted"] + r["fallbacks"], 24)
                self.assertEqual(r["tokens"], 0)
            self.assertTrue(
                all(
                    r["gpu_action"] == "keep" and (r["source"] or r["simulated_speed"] == 1)
                    for r in rows
                )
            )
            fallback = next(r for r in rows if r["checkpoint"] == 16 and not r["source"])
            held = optimizer.check_choice(meta, rows, fallback["task"], Path(tmp) / "held", None)
            self.assertEqual(held["tests"], [])
            with self.assertRaises(FileExistsError):
                optimizer.generate(device, seed, folder)
            with self.assertRaises(ValueError):
                optimizer.check_choice(meta, rows, "not-a-task", Path(tmp) / "absent", None)
            source = next((folder / "kernels").glob("*.cu"))
            source.write_text(source.read_text() + "// different program\n")
            with self.assertRaisesRegex(ValueError, "decision or source changed"):
                optimizer.replay(folder)

    def test_reject_malformed_descriptor(self):
        for key, value in (
            ("name", ""),
            ("bandwidth", 0),
            ("fp32", float("nan")),
            ("wave", 17),
            ("vendor", "  "),
            ("vendor", "A\nB"),
            ("fp32", 10.0),
        ):
            with self.assertRaises(ValueError):
                optimizer.descriptor(dict(optimizer.STANDARD, **{key: value}))
        for bad in (None, {}, {"name": "X", "wave": 64}):
            with self.assertRaises(ValueError):
                optimizer.descriptor(bad)
        for seed in (True, -3, 0.5, 2**63):
            with self.assertRaises(ValueError):
                optimizer.simulate(optimizer.STANDARD, seed)
