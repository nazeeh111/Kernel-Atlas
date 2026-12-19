"""Prices are accounting scenarios. No local timing reclassifies an archived choice."""

import csv
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from atlas.core import ROOT, read
from scripts import duration_cost


class DurationCost(unittest.TestCase):
    def test_all_orders_and_sensitivity(self):
        folder = ROOT / "results/diagnostics"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
            summary = duration_cost.write(Path(work))
            for name in ("duration.csv", "duration.json"):
                self.assertEqual(
                    (Path(work) / name).read_bytes(), (folder / name).read_bytes()
                )
        self.assertIsNone(summary["worker_hours"])
        self.assertEqual(summary["paired_scenarios"], 453)
        self.assertEqual(summary["charged_readings_including_prefixes"], 23856)
        with (folder / "duration.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        replay = read(folder / "duration-readback.json")
        self.assertEqual(
            (len(rows), summary["charged_readings_including_prefixes"]),
            (replay["comparisons"], replay["charged"]),
        )
        charged = {}
        for r in rows:
            a = int(r["incumbents"]) + int(r["probe_prefix"]) + int(r["six_probes"])
            b = int(r["incumbents"]) + int(r["direct_prefix"]) + int(r["six_displaced"])
            n = int(r["cap"])
            self.assertEqual((a, b), (int(r["probe_total"]), int(r["direct_total"])))
            if 2 * a <= b:
                h = int(r["max_extra_ticks_per_read_for_half"])
                self.assertLessEqual(2 * (a + n * h), b + n * h)
                self.assertGreater(2 * (a + n * (h + 1)), b + n * (h + 1))
                if n == 24 and r["matches_both"] == "True":
                    charged[r["device"]] = (a, b, h)
            else:
                self.assertEqual(r["max_extra_ticks_per_read_for_half"], "")
        self.assertEqual(
            charged,
            {
                case["id"]: (
                    sum(case["probe_ticks"].values()),
                    sum(case["direct_ticks"].values()),
                    case["max_extra_ticks_per_read_for_half"],
                )
                for case in replay["quality_and_half_at_24"]
            },
        )
        for mode in ("familiar-24", "withheld-24"):
            row = summary["groups"][mode]
            self.assertEqual(row["anchor_cheaper_than_displaced"], 63)
            x = row["overhead_in_mean_incumbents"]
            self.assertEqual(
                [x[k]["half_with_speed_and_admissions"] for k in ("0", "1", "10")],
                [1, 0, 0],
            )
            self.assertEqual(x["0"]["cheaper"], x["10"]["cheaper"])

    def test_bad_receipt(self):
        for val in (
            None,
            True,
            "1",
            Decimal(-1),
            Decimal("0.0001"),
            Decimal(0),
            Decimal("NaN"),
        ):
            with self.assertRaises((TypeError, ValueError)):
                duration_cost.tick(val)
        for ids in ([1, 1], [-1], [True], [2], []):
            with self.assertRaises(ValueError):
                duration_cost.paid([1, 2], ids)
        sample = {
            "admitted": "True",
            "chosen": "1",
            "reference": "0",
            "speed": "1.04",
            "failed": "0",
        }
        times = [Decimal("1.04"), Decimal("1.00")]
        self.assertEqual(
            duration_cost.terminal(sample, times, [0, 1]), ([1040, 1000], 1000)
        )
        for key, value in [
            ("reference", "1"),
            ("failed", "1"),
            ("admitted", "False"),
            ("speed", "1.03"),
        ]:
            with self.assertRaises(ValueError):
                duration_cost.terminal(sample | {key: value}, times, [0, 1])
