"""Boundary cases and a complete comparison against one stored Blackwell panel."""

import math
import unittest

from atlas.analysis import application
from challenge.runs import register
from crossed import evidence, reconfirm
from crossed import frame as f
from crossed import repayment as r
from followup.experiment import BILLING, registered
from stability import inputs, summary


class Repayment(unittest.TestCase):
    def test_infinite_thresholds_count_against_repayment(self):
        self.assertEqual(
            r.thresholds([1.0, 0.0, -1.0, 2.0], [0.5, 2.0, 3.0, 1.000001]),
            [500000, None, None, 500001],
        )
        x = r.distribution([1, 10**8, None, None], [True, False, True, False], [0.5])
        self.assertIsNone(x["high"])
        self.assertEqual(x["median"], 10**8)
        self.assertEqual(x["repaid_100000000"], 2)
        self.assertEqual(x["joint_paid_100000000"], 1)
        self.assertEqual(x["joint"], 2)
        self.assertEqual(x["finite_frequency"], 0.5)
        y = r.distribution([None] * 4, None, [0.0])
        self.assertIsNone(y["low"])
        self.assertIsNone(y["joint"])
        self.assertEqual(y["repaid_1000000000"], 0)

    def test_distinct_offers_and_cancelling_effects(self):
        tree = r.branches(
            [[(0, 0.5, 4.0, 4.0), (2, 0.5, 4.0, 2.0)], [(0, 0.25, 8.0, 8.0), (8, 0.75, 8.0, 10.0)]]
        )
        self.assertEqual(tree, {0: (0, 0.125), 2: (2, 0.125), 8: (-2, 0.375), 10: (0, 0.375)})
        with self.assertRaises(ValueError):
            r.branches([[(0, 0.9999, 1.0, 1.0)]])
        with self.assertRaises(ValueError):
            r.branches([[(0, 0.2, 1.0, 1.0), (0, 0.8, 1.0, 2.0)]])

    def test_misaligned_success_and_payback(self):
        with self.assertRaises(ValueError):
            r.distribution([10, 100], [True], [0.5])
        with self.assertRaises(ValueError):
            r.thresholds([1.0], [1.0, 2.0])

    def test_summation_rounding_cannot_change_any_integer(self):
        same = math.nextafter(1.0, 0.0)
        changed = math.nextafter(1.0, 2.0)
        receipt = r.payback(1.0, 2.0, 1.0)
        self.assertTrue(r.same_payment(receipt, same, 2.0, 1.0))
        self.assertFalse(r.same_payment(receipt, changed, 2.0, 1.0))
        row = dict(
            profile="P",
            seed="1",
            policy="budgeted",
            archive="available",
            checkpoint="16",
            gpu_seconds="1",
            source_seconds="0",
        )
        graph = {("P", 1, "budgeted"): dict(target=receipt, cold=receipt)}
        r.check_prices(graph, [row])
        with self.assertRaisesRegex(ValueError, "incorrect original price"):
            r.check_prices(graph, [dict(row, gpu_seconds=str(same))])
        with self.assertRaisesRegex(ValueError, "duplicate or unknown"):
            r.check_prices(graph, [row, row])

    def test_exact_equality_at_all_reported_horizons(self):
        from fractions import Fraction

        result = r.thresholds([0.7] * 3, [math.nextafter(0.7, 0.0), 0.7, math.nextafter(0.7, 1.0)])
        self.assertEqual(result, [1000000, 1000000, 1000001])
        for n in r.CALLS:
            for delta in (0.7, 0.125, 0.0035):
                centre = n * delta * 1.0e-6
                for seconds in (
                    math.nextafter(centre, 0.0),
                    centre,
                    math.nextafter(centre, math.inf),
                ):
                    observed = r.thresholds([delta], [seconds])[0]
                    self.assertEqual(
                        observed <= n, Fraction(seconds) * 10**6 <= Fraction(delta) * n
                    )

    def test_archived_case(self):
        case, path = next(iter(reconfirm.prior_paths().items()))
        root = f.check()
        with registered(), register():
            panel = inputs.unpack(path)["panel"]
            fixed = panel["scenario"]["fixed"]
            sc = evidence.scenario(*case, f.CANDIDATE)
            apps = {}
            for m in r.MODES:
                run = evidence.episode((*case, m), root)
                apps[m] = application(dict(run, policy=BILLING.get(m, m)), sc, 16)
            checks = {}
            for view in r.ASSOCIATIONS:
                result, _ = summary.comparison(panel, view, "fixed")
                checks[view, None] = result["joint"]
                checks[view, 1] = result["cold"]
            items = {
                key: (calls, passed, prob)
                for key, calls, passed, prob in r.repeat_one(sc, panel, apps, fixed, checks)
            }
            self.assertEqual(len(items), 40)
            for view in r.ASSOCIATIONS:
                warm, passed, prob = items[view, f.CANDIDATE, "available"]
                cold, other, cprob = items[view, f.CANDIDATE, "1"]
                self.assertEqual(prob, cprob)
                self.assertEqual(sum(passed), checks[view, None])
                self.assertLessEqual(sum(other), sum(passed))
                self.assertTrue(
                    all(
                        (x is None and y is None) or (x and y and x <= y)
                        for x, y in zip(warm, cold, strict=True)
                    )
                )
                self.assertEqual(cprob, items[r.ASSOCIATIONS[0], f.CANDIDATE, "available"][2])
            apps[fixed]["steps"][1]["selected"] = "swapped"
            with self.assertRaisesRegex(ValueError, "different graph"):
                r.stage_law(sc, panel, fixed, apps[fixed])
