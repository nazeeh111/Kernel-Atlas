"""Keep the checkpoint and all its comparison coordinates together."""

import math
import unittest
from fractions import Fraction

from crossed import operating as op


class Joint(unittest.TestCase):
    def test_exact_product_distinguishes_a_sub_ulp_mean(self):
        y = math.nextafter(1.0, 2.0)
        scale = 2**52
        a = op.TuplePrice(op.units(1.0, scale), 7, 225, 1, 0)
        b = op.TuplePrice(op.units(y, scale), 6, 550, 3, 0)
        win = op.aggregate([a] * 22 + [b])
        tie = op.repeated(a, 23)
        self.assertEqual((y ** (1 / 23)), 1.0)
        self.assertGreater(win.product, tie.product)
        self.assertLess(win.accepted, tie.accepted)
        self.assertEqual(
            op.strongest({"earlier": tie, "later": win}, ("earlier", "later")), "later"
        )
        self.assertFalse(op.bits(tie, win) & 1)
        self.assertTrue(op.bits(tie, win) & 2)

    def test_joint_decision_keeps_entire_point(self):
        us = op.TuplePrice(14, 7, 200, 3, 0)
        fast = op.TuplePrice(15, 7, 600, 8, 0)
        cheap = op.TuplePrice(11, 6, 300, 12, 0)
        self.assertEqual(op.bits(us, fast), 14)
        self.assertEqual(op.bits(us, cheap), 11)
        self.assertNotEqual(op.bits(us, fast), 15)
        self.assertNotEqual(op.bits(us, cheap), 15)
        self.assertEqual(op.bits(us, op.TuplePrice(14, 7, 400, 6, 0)), 15)

    def test_archive_priced_in_integer_units(self):
        a = op.TuplePrice(1, 1, 10, 0, 101)
        b = op.TuplePrice(1, 1, 22, 0, 0)
        self.assertEqual(op.bits(a, b), 15)
        self.assertEqual(op.bits(a, b, 100), 11)
        self.assertEqual(op.bits(a, b, 101), 15)
        self.assertIsNone(op.report_one(a, b, None, 1, 1)["token_ratio"])
        for repeats in (1, 3, 4):
            weighted = op.repeated(a, repeats)
            for h in (1, 10, 100, 101):
                budget = 2 * (Fraction(weighted.worker) + Fraction(weighted.source, h))
                self.assertEqual(
                    op.bits(weighted, op.repeated(b, repeats), h) == 15,
                    budget <= b.worker * repeats,
                )

    def test_order_and_feasibility_are_separate(self):
        policy = op.POOLS["all_caps"][0][0]
        arena = op.POOLS["all_caps"]
        x = op.TuplePrice(100, 1, 100, 300, 0)
        candidates = {k: x for k in arena}
        self.assertEqual(op.strongest(candidates, arena), (policy, 4))
        candidates[policy, 16] = x._replace(worker=99)
        self.assertEqual(op.strongest(candidates, arena), (policy, 16))
        candidates[policy, 8] = x._replace(accepted=2, tokens=600)
        self.assertEqual(op.strongest(candidates, arena), (policy, 8))
        with self.assertRaises(ValueError):
            op.units(0.125, 4)
