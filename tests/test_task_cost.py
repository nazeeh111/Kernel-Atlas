"""Check the reused schedule, a retuned shape and a discarded alternative."""

import copy
import csv
import gzip
import json
import math
import unittest
from fractions import Fraction

from atlas.core import ROOT
from crossed.economics import score_range, task_cost


class TaskCosts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(ROOT / "traces/crossed/RTX4090/1486247482/budgeted.json.gz") as stream:
            cls.trajectory = json.load(stream)["run"]
        with (ROOT / "results/crossed/points.csv").open(newline="") as stream:
            [row] = [
                r
                for r in csv.DictReader(stream)
                if r["policy"] == "budgeted"
                and r["archive"] == "available"
                and r["checkpoint"] == "16"
                and r["seed"] == "1486247482"
            ]
        cls.paid = {k: float(row[k]) for k in ("gpu_seconds", "source_seconds")}

    def test_reused_score_and_repayment(self):
        x = task_cost(self.trajectory, "axpby-377x1031x1-s2", self.paid, calls=423848301)
        self.assertEqual(x["task"]["first_schedule"], "b128w4s")
        self.assertEqual(x["task"]["acquisition"], "reuse")
        self.assertEqual(x["task"]["selection"], "b128w4s")
        bill = x["projection"]
        self.assertEqual(bill["break_even_calls"], 423848301)
        n = Fraction(self.paid["gpu_seconds"]) * 10**6 / Fraction(bill["saving_us_per_call"])
        self.assertEqual(math.ceil(n), bill["break_even_calls"])
        self.assertTrue(0 <= bill["net_worker_seconds"] < 1e-6 * bill["saving_us_per_call"])
        self.assertLess(x["score_range"]["low"], x["score_range"]["high"])
        faster = task_cost(self.trajectory, "axpby-377x1031x1-s2", self.paid, incumbent_reduction=10)
        self.assertIsNone(faster["projection"]["break_even_calls"])

    def test_fallback_never_releases_a_timing_and_retune_replaces_first_choice(self):
        x = task_cost(self.trajectory, "axpby-512x1024x1-s1", self.paid, calls=10**12)
        self.assertEqual(x["task"]["selection"], "incumbent")
        self.assertIsNone(x["score_range"])
        self.assertIsNone(x["projection"]["break_even_calls"])
        self.assertEqual(x["projection"]["net_worker_seconds"], -self.paid["gpu_seconds"])
        y = task_cost(self.trajectory, "axpby-191x513x1-s1", self.paid, uses=1)
        self.assertEqual(y["task"]["first_schedule"], "b128w4s")
        self.assertEqual(y["task"]["selection"], "b128w1p")
        self.assertEqual(y["projection"]["upfront_s"], sum(self.paid.values()))

    def test_wrong_schedule_and_missing_scores(self):
        for key in ("code", "score_us"):
            raw = copy.deepcopy(self.trajectory)
            t = next(
                t for f in raw["families"] for t in f["tasks"] if t["task"] == "axpby-377x1031x1-s2"
            )
            q = t["confirmations"][-1]
            if key == "code":
                q[key] = "b64w1p"
            else:
                q[key]["generated"].pop()
            with self.assertRaisesRegex(ValueError, "inconsistent task measurement"):
                task_cost(raw, t["task"], self.paid)

    def test_all_slower_reports_infinite_thresholds(self):
        block = dict(vendor=[1.0] * 41, compiled=[2.0] * 41, generated=[1.1] * 41)
        x = score_range(block, 200, 0)
        self.assertEqual(x["finite"], 0)
        self.assertTrue(all(x[v] is None for v in ("low", "median", "high")))
