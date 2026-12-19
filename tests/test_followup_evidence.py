"""Coverage of the stricter comparator, paired profile explorer and label readback."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from atlas.core import ROOT, read
from scripts import matched, measurements, strongest, thresholds, unseen_audit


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
        self.assertEqual(len(rows), 23 * len(strongest.POOLS))
        for r in rows:
            if "_both" in r["pool"] or "_matched" in r["pool"]:
                self.assertEqual(r["selected_cap"], r["reference_cap"])
                self.assertEqual(r["matched_cap"], "True")
            self.assertEqual(
                float(r["speed_ratio"]),
                float(r["selected_speed"]) / float(r["reference_speed"]),
            )
            self.assertEqual(
                int(r["admission_gap"]),
                int(r["selected_count"]) - int(r["reference_count"]),
            )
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

    def test_independent_checkpoint_reselection(self):
        table = ROOT / "results/frontiers/points.csv"
        folder = ROOT / "results/diagnostics"
        choices = folder / "checkpoints.csv"
        totals, pairs, same = matched.analyze(table, choices)
        self.assertEqual(totals, read(folder / "matched.json"))
        self.assertEqual((len(pairs), len(same)), (693, 23))
        self.assertTrue(all(r["selected_cap"] == r["reference_cap"] for r in pairs))
        self.assertEqual(sum(r["joint"] for r in same), 3)
        self.assertTrue(all(r["reference_tokens"] > 0 for r in same))
        rows = matched.read(choices)
        self.assertEqual(rows[0]["pool"], "agents_matched")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for name, data in (("matched-all.csv", pairs), ("matched-agents.csv", same)):
                check = Path(tmp) / name
                matched.write(check, data)
                self.assertEqual((folder / name).read_bytes(), check.read_bytes())
            bad = Path(tmp) / "swapped.csv"
            for field in (
                "reference",
                "reference_cap",
                "matched_cap",
                "reference_worker_s",
                "reference_tokens",
                "reference_count",
                "reference_speed",
                "speed_ratio",
            ):
                first = rows[0] | {field: rows[1][field]}
                self.assertNotEqual(first, rows[0])
                matched.write(bad, [first, *rows[1:]])
                with self.subTest(field=field), self.assertRaises(ValueError):
                    matched.analyze(table, bad)

    def test_scorecard(self):
        panel = thresholds.collect()
        outcomes = [v for rows in panel.values() for _, _, v in rows]
        self.assertEqual(
            list(map(sum, zip(*outcomes, strict=True))), [14, 21, 7, 23, 3, 0]
        )
