"""Coverage of the stricter comparator, paired profile explorer and label readback."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from atlas.core import ROOT, read
from scripts import measurements, strongest, thresholds, unseen_audit


class DiagnosticViews(unittest.TestCase):
    def test_profile_summary(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            t = Path(tmp)
            measurements.generate(t / "view.html", t)
            self.assertEqual(
                (ROOT / "docs/measurements.html").read_bytes(),
                (t / "view.html").read_bytes(),
            )
            for f in ("discordance.csv", "profile-outcomes.csv", "trial-overlap.csv"):
                self.assertEqual(
                    (ROOT / "results/diagnostics" / f).read_bytes(),
                    (t / f).read_bytes(),
                )
        x = measurements.overlap()
        self.assertEqual(sum(r["probe_trial_in_direct"] for r in x), 312)
        self.assertEqual(sum(r["wins"] for r in x), 0)

    def test_independent_readback(self):
        check = unseen_audit.audit()
        self.assertEqual(check["forecasts"], 22050)
        self.assertEqual(check["decisions"], 2520)
        self.assertEqual(check["gpu_action"], "keep")
        self.assertIsNone(check["upstream"])

    def test_charged_reuses(self):
        a = {"worker": 5, "setup": 2}
        b = {"worker": 11, "setup": 0}
        self.assertEqual(strongest.uses(a, b), 4)
        self.assertIsNone(strongest.uses(a, b | {"worker": 10}))
        self.assertEqual(strongest.uses(a | {"setup": 0}, b | {"worker": 10}), 1)
        with self.assertRaises(ValueError):
            strongest.uses(a, b | {"setup": 1})

    def test_strict_comparator(self):
        with (ROOT / "results/diagnostics/checkpoints.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 92)
        for r in rows:
            cost = float(r["suite_worker_s"])
            s = float(r["source_build_s"])
            ref = float(r["reference_worker_s"])
            passed = (
                float(r["speed_ratio"]) >= 1
                and int(r["admission_gap"]) >= 0
                and 2 * int(r["model_tokens"]) <= int(r["reference_tokens"])
                and 2 * cost <= ref
            )
            self.assertEqual(passed, r["joint"] == "True")
            if passed:
                k = int(r["joint_uses"])
                self.assertLessEqual(2 * (cost + s / k), ref)
                self.assertGreater(2 * (cost + s / (k - 1)), ref)
        pools = read(ROOT / "results/diagnostics/checkpoints.json")["pools"]
        for key in strongest.POOLS:
            total = sum(r["joint"] == "True" for r in rows if r["pool"] == key)
            self.assertEqual(total, pools[key]["met"]["joint"])
        self.assertEqual(pools["agents_any"]["met"]["joint"], 5)
        self.assertEqual(pools["expanded_any"]["joint_zero_price_tokens"], 3)

    def test_scorecard(self):
        panel = thresholds.collect()
        outcomes = [v for rows in panel.values() for _, _, v in rows]
        self.assertEqual(
            list(map(sum, zip(*outcomes, strict=True))), [8, 18, 22, 23, 7, 0]
        )
