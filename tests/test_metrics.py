import math
import unittest

from atlas.metrics import compare, dominates, joint, lower_median, payback, suite


class Metrics(unittest.TestCase):
    def test_timing(self):
        sample = dict(compiled=[2] * 31, generated=[1] * 31)
        self.assertTrue(compare(sample)["passes"])
        self.assertFalse(compare(dict(sample, vendor=[1] * 31))["passes"])
        self.assertIsNone(lower_median([1, 2]))
        for bad in (0, -5, math.nan, math.inf, False):
            with self.assertRaises(ValueError):
                compare(dict(sample, generated=[bad] * 31))
        with self.assertRaises(ValueError):
            compare(dict(sample, compiled=[2] * 30))

    def test_payback(self):
        self.assertIsNone(payback(1, 4, 5)["calls"])
        self.assertIsNone(payback(1, 5, 4, False)["calls"])
        self.assertEqual(payback(1, 7, 4)["calls"], 333334)

    def test_includes_fallback(self):
        rows = [dict(task="A", accepted=True, speed=4), dict(task="B", accepted=False, speed=10)]
        summary = suite(rows, 2)
        self.assertEqual(summary["speed"], 2)
        self.assertEqual(summary["coverage"], 0.5)
        with self.assertRaises(ValueError):
            suite(rows[:1], 2)
        with self.assertRaises(ValueError):
            suite(rows[:1] * 2, 2)

    def test_both_costs_same_reference(self):
        point = dict(speed=1.1, coverage=0.4, gpu_seconds=2, tokens=30)
        a = dict(point, gpu_seconds=1, tokens=15)
        self.assertTrue(joint(a, point)["pass"])
        self.assertTrue(dominates(a, point))
        self.assertFalse(joint(dict(a, tokens=16), point)["pass"])
        self.assertFalse(joint(dict(a, gpu_seconds=1.01), point)["pass"])
        self.assertFalse(joint(dict(a, tokens=None), point)["pass"])
        self.assertFalse(joint(dict(a, coverage=0.3), point)["pass"])
