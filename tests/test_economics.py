"""Bind the price calculator to the verified host and simulation records."""

import math
import unittest

from atlas.core import ROOT, read
from crossed.economics import estimate


class ApplicationPrices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = read(ROOT / "results/host-replication.json")
        cls.graph = cls.sample["simulation"]["budgeted"]
        cls.archive = read(ROOT / "results/billing/summary.json")["shared_archive"]["worker_s"]

    def test_first_recoverable_call(self):
        n = 495119331
        early = estimate(self.graph, self.archive, calls=n - 1)
        exactly = estimate(self.graph, self.archive, calls=n)
        self.assertEqual(n, early["break_even_calls"])
        self.assertLess(early["net_worker_seconds"], 0)
        self.assertGreaterEqual(exactly["net_worker_seconds"], 0)
        cold = estimate(self.graph, self.archive, uses=1)
        self.assertEqual(cold["break_even_calls"], 2922842818)
        self.assertLess(
            exactly["break_even_calls"],
            estimate(self.graph, self.archive, uses=100)["break_even_calls"],
        )
        self.assertIsNone(self.sample["host"]["graph"]["cpu_payback"]["calls"])

    def test_exact_equality_at_one_million_calls(self):
        from atlas.metrics import payback

        a = payback(0.7, 1.4, 0.7)
        graph = dict(before_us=1.4, after_us=0.7, target=a, cold=a)
        equality = estimate(graph, 0, calls=1000000)
        self.assertEqual(equality["break_even_calls"], 1000000)
        self.assertEqual(equality["net_worker_seconds"], 0.0)
        self.assertLess(estimate(graph, 0, calls=999999)["net_worker_seconds"], 0.0)

    def test_faster_incumbent(self):
        threshold = estimate(self.graph, self.archive)["erase_gain_pct"]
        self.assertTrue(2.77 < threshold < 2.78)
        for pct in (threshold, 2.78, 3.0, 10.0):
            ans = estimate(self.graph, self.archive, incumbent_reduction=pct, calls=1000000000)
            self.assertIsNone(ans["break_even_calls"])
            self.assertLess(ans["net_worker_seconds"], 0)
        self.assertIsNotNone(
            estimate(self.graph, self.archive, incumbent_reduction=2.77)["break_even_calls"]
        )

    def test_preserve_identical_graph(self):
        other = self.sample["simulation"]["original"]
        old = estimate(other, self.archive)
        new = estimate(self.graph, self.archive)
        self.assertEqual(old["saving_us_per_call"], new["saving_us_per_call"])
        self.assertLess(old["break_even_calls"], new["break_even_calls"])
        with self.assertRaises(ValueError):
            estimate(dict(self.graph, before_us=22), self.archive)

    def test_invalid_charges(self):
        for n in (0, True, 1.5, -2):
            with self.assertRaises(ValueError):
                estimate(self.graph, self.archive, uses=n)
        for percent in (True, 100, -0.2, math.inf, math.nan):
            with self.assertRaises(ValueError):
                estimate(self.graph, self.archive, incumbent_reduction=percent)
        for count in (-1, False, math.nan):
            with self.assertRaises(ValueError):
                estimate(self.graph, self.archive, calls=count)
