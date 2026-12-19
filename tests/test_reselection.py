"""Check composition multiplicities and the selected comparator's bills."""

import csv
import itertools
import unittest
from collections import Counter

from atlas.core import ROOT, read
from scripts.reselect import compositions, percentile


class Reselection(unittest.TestCase):
    def test_multiplicities(self):
        brute = Counter(
            tuple(d.count(i) for i in range(6))
            for d in itertools.product(range(6), repeat=6)
        )
        self.assertEqual(dict(compositions(6)), brute)
        self.assertEqual(len(brute), 462)
        self.assertEqual(brute[(1,) * 6], 720)
        self.assertEqual(percentile([(1, 98), (2, 2)], 0.975), 1)

    def test_same_point(self):
        root = ROOT / "results/frontiers"
        with (root / "resampling.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with (root / "comparisons.csv").open(newline="") as stream:
            refs = {
                (r["seed"], r["reference"] + "-" + r["reference_cap"]): r
                for r in csv.DictReader(stream)
                if r["archive"] == "available"
            }
        self.assertEqual(len(rows), 46)
        self.assertEqual(len({(r["pool"], r["seed"]) for r in rows}), 46)
        for row in rows:
            ref = refs[row["seed"], row["reference"]]
            self.assertEqual(row["joint"], ref["pass"])
            self.assertAlmostEqual(float(row["time_ratio"]), float(ref["worker_ratio"]))
            self.assertAlmostEqual(
                float(row["speed_ratio"]), float(ref["relative_speed"])
            )
            self.assertEqual(
                sum(int(x.split(":")[1]) for x in row["reselections"].split()), 6**6
            )
            if row["pool"] == "agents":
                self.assertEqual(ref["fastest_agent"], "True")
        for pool, d in read(root / "resampling.json").items():
            self.assertEqual(
                sum(row["joint"] == "True" for row in rows if row["pool"] == pool),
                d["joint"],
            )
