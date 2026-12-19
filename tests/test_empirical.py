"""Check real-input application replay and both explanatory decompositions."""

from __future__ import annotations

import copy
import csv
import math
import statistics
import unittest
from collections import defaultdict

from atlas.core import ROOT, digest, read
from tiles import digits


def rows(path):
    with (ROOT / "results" / path).open(newline="") as f:
        return list(csv.DictReader(f))


class DigitReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = ROOT / "traces/digits/pilot"
        cls.data = read(cls.pilot / "raw.json")

    def test_first_checkout_and_oracle(self):
        proof = digits.report(self.data)
        self.assertEqual(proof, read(self.pilot / "payback.json"))
        self.assertFalse(self.data["clean"])
        self.assertEqual(proof["correct_labels"], 110)
        self.assertEqual(proof["checked_distances"], 400 * 127 * 193)
        self.assertEqual(proof["gpu_action"], "keep")
        self.assertIsNone(proof["gpu_hours"])
        self.assertIsNone(proof["host_payback"]["calls"])

    def test_check_charges_and_safety_even_when_rehashed(self):
        for k in (
            "wrong_id",
            "short",
            "free",
            "missing",
            "order",
            "sanitizer",
            "token",
            "partial",
            "speed",
        ):
            with self.subTest(k=k):
                b = copy.deepcopy(self.data)
                final = b["builds"][-1]
                obs = final["observations"]
                if k == "wrong_id":
                    obs["neighbors"][1] += 1
                elif k == "short":
                    obs["rounds"].pop()
                elif k == "free":
                    b["campaign_s"] = final["execution_s"]
                elif k == "missing":
                    b["builds"].pop()
                elif k == "order":
                    obs["rounds"][0][0] = obs["rounds"][0][1]
                elif k == "sanitizer":
                    b["builds"][0]["flags"].remove("-fsanitize=address,undefined")
                elif k == "token":
                    b["model_tokens"] = None
                elif k == "partial":
                    final["status"] = "executing"
                else:
                    obs["rounds"][0][0][1] = 0
                del b["digest"]
                b["digest"] = digest(b)
                with self.assertRaises(ValueError):
                    digits.report(b)


class Diagnostics(unittest.TestCase):
    def test_specificity(self):
        report = read(ROOT / "results/attribution/attribution.json")
        swaps = rows("attribution/swaps.csv")
        for regime in ("familiar", "withheld"):
            data = [s for s in swaps if s["regime"] == regime]
            groups = defaultdict(set)
            for r in data:
                groups[r["group"]].add(r["recipient"])
            self.assertEqual(sum(map(len, groups.values())), 65)
            expected = {(i, j) for g in groups.values() for i in g for j in g}
            self.assertEqual({(s["recipient"], s["donor"]) for s in data}, expected)
            self.assertEqual(len(data), len(expected))
            own = [float(r["error"]) for r in data if r["recipient"] == r["donor"]]
            self.assertAlmostEqual(
                statistics.fmean(own), report[regime]["identity"]["matched"]
            )

    def test_equal_budget_uses_third_local_trial(self):
        report = read(ROOT / "results/attribution/attribution.json")
        records = rows("attribution/decomposition.csv")
        for regime in ("familiar", "withheld"):
            data = [s for s in records if s["regime"] == regime]
            self.assertEqual(len(data), 65 * 6)
            self.assertEqual(len({(s["device"], s["op"]) for s in data}), len(data))
            for r in data:
                self.assertAlmostEqual(
                    float(r["two_local_each"]) - float(r["next_direct_trial"]),
                    float(r["equal_lookups"]),
                )
            ratio = math.exp(statistics.fmean(float(r["equal_lookups"]) for r in data))
            self.assertAlmostEqual(
                ratio, report[regime]["opportunity"]["equal_lookups"]["speed_ratio"]
            )
            self.assertLess(ratio, 1)

    def test_oracle_and_misses(self):
        data = rows("diagnostics/headroom.csv")
        self.assertEqual(len(data), 23 * 24)
        self.assertEqual(sum(s["opportunity"] == "True" for s in data), 199)
        self.assertEqual(sum(s["admitted"] == "True" for s in data), 152)
        for s in data:
            self.assertEqual(float(s["best_ratio"]) >= 1.03, s["opportunity"] == "True")
            self.assertLessEqual(
                float(s["selected_ratio"]), max(1.0, float(s["best_ratio"]))
            )
            if s["selected"] == "incumbent":
                self.assertEqual(float(s["selected_ratio"]), 1.0)
            if s["category"] == "compute":
                self.assertEqual(s["opportunity"], "False")
