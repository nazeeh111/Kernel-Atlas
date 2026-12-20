"""Exercise the exact charge before and after each complete transfer checkpoint."""

import unittest
from fractions import Fraction

from atlas.core import digest
from challenge.runs import stats
from crossed import cutoffs as c
from crossed import deadline as d
from crossed import evidence
from crossed import frame as f


class Prices(unittest.TestCase):
    def test_all_last_nanoseconds(self):
        count = 0
        root = f.check()
        for profile, seed in f.DRAWS:
            parent = evidence.episode((profile, seed, f.CANDIDATE), root)
            uncut = c.reference(parent, d.Limit(4000 * d.NS))
            for stage in uncut["checkpoints"]:
                cap = stage["checkpoint"]
                point = stats(parent, cap)
                fee = stage["paid_ns"]
                with self.subTest(profile=profile, seed=seed, cap=cap):
                    self.assertEqual(
                        (stage["speed"], stage["accepted"]), (point["speed"], point["accepted"])
                    )
                    self.assertTrue(0 <= fee - point["gpu_seconds"] * d.NS <= stage["events"])
                    exact = c.reference(parent, d.Limit(fee))
                    short = c.reference(parent, d.Limit(fee - 1))
                    self.assertGreaterEqual(exact["receipt"]["returned_cap"], cap)
                    self.assertLess(short["receipt"]["returned_cap"], cap)
                    self.assertEqual(short["receipt"]["paid_ns"], fee - 1)
                    self.assertEqual(digest(stage), digest(exact["checkpoints"][f.CAPS.index(cap)]))
                    count += 1
        self.assertEqual(count, 69)

    def test_allowances_round_down(self):
        for amount in (255.12345, 321.1111111115, 645.5):
            cases = list(c.conditions([("profile", 55, dict(gpu_seconds=amount))]))
            self.assertEqual(cases[0][-1], d.Limit(283 * d.NS))
            for i, h in enumerate((None, 1, 10, 100), 1):
                x = cases[i][-1]
                self.assertEqual(x.archive_uses, h)
                self.assertLessEqual(2 * x.worker_ns, Fraction(amount) * d.NS)
                self.assertLess(Fraction(amount) * d.NS, 2 * (x.worker_ns + 1))
