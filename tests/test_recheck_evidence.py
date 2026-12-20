"""Issue-level tests on real timing streams. Alter only in-memory copies."""

from __future__ import annotations

import copy
import math
import unittest
from importlib.util import find_spec

from atlas.core import digest, read
from scripts import worker_bounds
from stability import inputs, summary, validate


class PanelIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = next(iter(inputs.scenarios()))
        record = inputs.unpack(inputs.TRACES / "panels/draw-00.json.gz")
        cls.panel = record["panel"]
        if digest(cls.panel) != record["digest"]:
            raise ValueError("bad fixture")
        cls.policy = cls.case["choice"]

    def test_paid_rejected_offers(self):
        p = self.panel
        probs = validate.validate_offers(p, self.case, False)
        self.assertEqual(set(probs), set(p["offers"]))
        saw_rejection = False
        for method, point in p["scenario"]["points"].items():
            launches = []
            accepted = []
            for t, code in point["offered"].items():
                k = t + "/" + code
                raw = p["offers"][k]["owners"][method]["triplets"]
                passed, ratio, seconds = validate.scalar(raw)
                launches.append(seconds)
                if passed:
                    accepted.append(ratio)
                else:
                    saw_rejection = True
                    self.assertGreater(seconds, 0)
            row = p["series"]["separate"][method]
            self.assertAlmostEqual(
                row["worker"][0],
                point["worker"] - point["terminal_launch"] + math.fsum(launches),
            )
            self.assertEqual(row["mask"][0].bit_count(), len(accepted))
            self.assertAlmostEqual(row["speed"][0], math.prod(accepted) ** (1 / 24))
        self.assertTrue(saw_rejection)

    def test_tampered_worker_and_admission_series(self):
        for field, index, text in (
            ("worker", 0, "numerical mismatch"),
            ("mask", -1, "wrong admission series"),
        ):
            altered = copy.deepcopy(self.panel)
            row = altered["series"]["shared"][self.policy][field]
            row[index] = row[index] * 0.9 if field == "worker" else row[index] ^ 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, text):
                validate.validate_offers(altered, self.case, False)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_later_worker_discount_requires_replay(self):
        altered = copy.deepcopy(self.panel)
        altered["series"]["separate"][self.policy]["worker"][-1] *= 0.999
        with self.assertRaisesRegex(ValueError, "full worker time"):
            validate.validate_offers(altered, self.case, True)

    def test_resource_bound_is_independent_of_admission(self):
        records = list(worker_bounds.compare(self.panel))
        modified = copy.deepcopy(self.panel)
        totals = modified["series"]["separate"][self.policy]
        totals["mask"] = [0] * inputs.REPS
        totals["speed"] = [1.0] * inputs.REPS
        self.assertEqual(records, list(worker_bounds.compare(modified)))
        totals["worker"][-1] = 0.5
        with self.assertRaisesRegex(ValueError, "outside the interval"):
            list(worker_bounds.compare(modified))

    def test_resource_bound_rounds_outward(self):
        self.assertEqual(worker_bounds.decision(0, 0), "pass")
        self.assertEqual(worker_bounds.decision(-1, 0), "uncertain")
        self.assertEqual(worker_bounds.decision(-2, -1), "fail")
        self.assertEqual(
            worker_bounds.consensus([{"b": "fail"}, {"b": "pass"}], "b"), "uncertain"
        )
        with self.assertRaisesRegex(ValueError, "timing law"):
            list(worker_bounds.compare(self.panel | {"sigma": 0.04}))
        for name, point in self.panel["scenario"]["points"].items():
            lo, hi = worker_bounds.bounds(self.panel, name)
            fixed = point["worker"] - point["terminal_launch"]
            seconds = (
                sum(
                    sum(self.panel["offers"][t + "/" + k]["nominal_us"])
                    for t, k in point["offered"].items()
                )
                * 103e-6
            )
            for bound, edge in ((lo, fixed + seconds / 2), (hi, fixed + seconds * 2)):
                self.assertLess(abs(bound / 1e9 - edge), 1.01e-6)
            self.assertLess(lo / 1e9, fixed + seconds / 2)
            self.assertGreater(hi / 1e9, fixed + seconds * 2)

    def test_paired_reference_and_identical_programs(self):
        for mode in inputs.ASSOCIATIONS:
            fixed, single = summary.comparison(self.panel, mode, "fixed")
            best, reselect = summary.comparison(self.panel, mode, "reselected")
            self.assertEqual(sum(single), fixed["joint"])
            self.assertEqual(sum(reselect), best["joint"])
            self.assertGreaterEqual(fixed["speed"], best["speed"])
            if mode == "shared":
                self.assertEqual(best["speed_ties"], best["identical_choices"])


class IssuedReports(unittest.TestCase):
    def test_every_trial_and_offer_is_accounted_for(self):
        result = read(inputs.RESULTS / "summary.json")
        audit = read(inputs.RESULTS / "readback.json")
        charge = result["cost"]
        self.assertEqual(audit["exact_pass_cutoff"], validate.critical())
        self.assertEqual(audit["regenerated_triplets"], charge["simulated_triplets"])
        self.assertEqual(audit["regenerated_triplets"], 953 * 2048 * 103)
        self.assertIsNone(charge["actual_gpu_hours"])
        self.assertEqual(charge["new_model_tokens"], 0)
        self.assertIsNone(result["physical_savings_verified"])
        rows = inputs.table(inputs.RESULTS / "comparisons.csv")
        self.assertEqual(len(rows), 92)
        for name, v in result["by_condition"].items():
            counts = v["distribution_of_counts"]
            self.assertEqual(sum(counts.values()), inputs.REPS)
            group = [r for r in rows if r["clocks"] + "_" + r["reference"] == name]
            self.assertEqual(sum(r["was_passed"] == "True" for r in group), 3)
            joint = sum(int(k) * n for k, n in counts.items())
            self.assertEqual(joint, sum(int(r["joint"]) for r in group))
            self.assertEqual(joint, v["joint"])
            self.assertEqual(sum(int(r["cold"]) for r in group), v["joint_cold"])
