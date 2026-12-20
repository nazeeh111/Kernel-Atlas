"""Separate calibration and per-task trial budgets on the public fixed-probe run."""

import copy
import unittest

from atlas.archive import load_panel
from atlas.core import ROOT, read
from crossed import trials


class TrialCounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = load_panel(ROOT / "traces/test/fixed.json.gz")
        cls.split = read(ROOT / "protocols/split.json")
        cls.prices = {
            int(r["checkpoint"]): r
            for r in trials.rows(trials.f.OUT / "points.csv")
            if r["archive"] == "available"
            and r["policy"] == "fixed"
            and r["seed"] == str(cls.record["seed"])
            and r["profile"] == "H100"
        }

    def test_disjoint_probes_are_charged_once(self):
        for cap in (4, 8, 16):
            bill = trials.count(self.record, self.split, cap, self.prices[cap])
            self.assertEqual(bill["local"], 24 * cap)
            self.assertEqual(bill["maximum"], cap)
            self.assertEqual(bill["calibration"], 6)
            self.assertEqual(bill["combined"], 24 * cap + 6)
            self.assertAlmostEqual(
                bill["calibration_s"], sum(p["gpu_seconds"] for p in self.record["probes"])
            )
            self.assertAlmostEqual(
                bill["total_worker_s"], bill["calibration_s"] + bill["local_with_checks_s"]
            )

    def test_extra_trial_or_unbilled_calibration_cannot_hide(self):
        bad = copy.deepcopy(self.record)
        t = bad["families"][0]["tasks"][0]
        t["history"].append(t["history"][0])
        with self.assertRaisesRegex(ValueError, "cap exceeded"):
            trials.count(bad, self.split, 16, self.prices[16])
        bad = copy.deepcopy(self.record)
        bad["probes"][0]["task"] = self.split["test"][0]["id"]
        with self.assertRaisesRegex(ValueError, "outside the calibration"):
            trials.count(bad, self.split, 16, self.prices[16])
        with self.assertRaisesRegex(ValueError, "dropped trial charges"):
            trials.count(self.record, self.split, 16, dict(self.prices[16], probe_seconds=0))
