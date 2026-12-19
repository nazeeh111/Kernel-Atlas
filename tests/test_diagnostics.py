"""Test the consistency checks on released trials and membership changes."""

from __future__ import annotations

import unittest

from atlas.checks import equivalent
from atlas.core import ROOT, read
from scripts import clean_check, robustness


class Diagnostics(unittest.TestCase):
    def test_trial_and_operator_keys(self):
        s = robustness.run()
        equivalent(s, read(ROOT / "results/diagnostics/robustness.json"))
        self.assertEqual(s["scoring"]["same_key_reuses"], 268)
        ids = {row["score"] for row in s["scoring"]["example"]["by_cap"].values()}
        self.assertEqual(len(ids), 3)
        for regime in ("familiar", "withheld"):
            by = s[regime]["by_operator"]
            self.assertAlmostEqual(
                sum(x["signed_share_of_drop"] for x in by.values()), 1.0
            )
            self.assertGreater(by["xger"]["signed_share_of_drop"], 0.67)
            for cut in s[regime]["omit_one"].values():
                self.assertGreater(cut["relative_drop"], 0)
                self.assertLess(cut["matched_budget_ratio"], 1)

    def test_rebuild_identity(self):
        for raw in ("graph", "transfer"):
            data = read(clean_check.HERE / raw / "raw.json")
            clean_check.checkout(data)
            for bad in (
                {"clean_checkout": False},
                {"clean_checkout": 1},
                {"git_head": None},
            ):
                with self.assertRaises(ValueError):
                    clean_check.checkout(data | bad)
        with self.assertRaises(ValueError):
            clean_check.checkout(read(clean_check.DIGITS / "pilot/raw.json"), True)

    def test_clean_payback(self):
        s = clean_check.check()
        equivalent(s, read(ROOT / "results/diagnostics/clean.json"))
        self.assertIsNone(s["verified_gpu_savings"])
        self.assertEqual(s["modeled_application"]["calls"], 347142299)
        self.assertTrue(
            all(s[k]["calls"] is None for k in ("application", "digits", "standalone"))
        )
