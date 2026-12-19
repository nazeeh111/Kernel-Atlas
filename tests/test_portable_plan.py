"""Exercise the user-facing API with measured and incomplete inputs."""

from __future__ import annotations

import copy
import unittest
from importlib.util import find_spec

from atlas.core import ROOT, read


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class MeasurementPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.portable_plan import Planner

        cls.suggest = Planner()
        cls.example = read(ROOT / "examples/portability.json")

    def test_profile_with_real_purchases(self):
        original = copy.deepcopy(self.example)
        for i in range(6):
            reply = self.suggest(
                {**original, "observations": original["observations"][:i]}
            )
            self.assertEqual(reply["phase"], "calibrate")
            self.assertEqual(len(reply["next"]), 6 - i)
            self.assertEqual(
                reply["next"][0]["ticket"], original["observations"][i]["ticket"]
            )
        plan = self.suggest(original)
        self.assertEqual(plan["estimator"], "probes")
        self.assertEqual(plan["paid"], 6)
        self.assertEqual(len(plan["next"]), 18)
        self.assertEqual(len({r["ticket"] for r in plan["next"]}), 18)
        self.assertEqual(original, self.example)

    def test_nonfinite_wrong_vendor_unknown_rows(self):
        for bad in (-1, float("nan"), False, 0, "1"):
            r = copy.deepcopy(self.example)
            r["observations"][0]["duration"] = bad
            with self.assertRaises(ValueError):
                self.suggest(r)
        for wrong in (
            {"strategy": "fixed"},
            {"regime": "withheld"},
            {"budget": 48},
            {"device": {"cu": 2, "vendor": "Intel", "mhz": 2}},
            {"foo": "test"},
        ):
            with self.assertRaises(ValueError):
                self.suggest(self.example | wrong)
        r = copy.deepcopy(self.example)
        r["observations"].reverse()
        with self.assertRaises(ValueError):
            self.suggest(r)

    def test_charge_failed_calibration_and_reference(self):
        r = copy.deepcopy(self.example)
        first = r["observations"][0]
        first.pop("duration")
        first["failed"] = True
        p = self.suggest(r)
        self.assertEqual(p["paid"], 6)
        self.assertEqual(p["failed"], 1)
        self.assertEqual(p["estimator"], "hardware")
        self.assertEqual(len(p["next"]), 18)
        r["observations"].extend(
            {"ticket": j["ticket"], "failed": True} for j in p["next"]
        )
        last = self.suggest(r)
        self.assertEqual(last["phase"], "complete")
        self.assertEqual(last["failed"], 19)
        self.assertEqual(last["gpu_action"], "keep")
        self.assertEqual(last["paid"], 24)
        self.assertIsNone(last["gpu_hours"])
        self.assertTrue(
            all(
                j["next"] == "keep" and not j["reference_valid"]
                for j in last["results"].values()
            )
        )

    def test_no_deployment_even_with_optimistic_times(self):
        request = {
            "device": {"vendor": "new", "cu": 2, "mhz": 1},
            "budget": 24,
            "regime": "withheld",
            "strategy": "hardware",
        }
        plan = self.suggest(request)
        self.assertEqual(len(plan["next"]), 24)
        request["observations"] = [
            {"ticket": j["ticket"], "duration": 8 if j["role"] == "reference" else 1}
            for j in plan["next"]
        ]
        last = self.suggest(request)
        self.assertTrue(
            all(
                r["screen_ratio"] == 8 and r["next"] == "independent_verification"
                for r in last["results"].values()
            )
        )
        self.assertEqual(last["gpu_action"], "keep")
        self.assertIsNone(last["generated_coverage"])
        request["observations"].append(request["observations"][0])
        with self.assertRaises(ValueError):
            self.suggest(request)
