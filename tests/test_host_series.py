"""Cross-check the three CPU releases against their measured, ordered rounds."""

from __future__ import annotations

import statistics as st
import unittest
from unittest.mock import patch

from atlas.checks import equivalent
from atlas.core import ROOT, read
from scripts import host_series


class History(unittest.TestCase):
    def test_medians_and_prices_from_paired_observations(self):
        totals = host_series.summarize()
        equivalent(totals, read(ROOT / "results/diagnostics/host-series.json"))
        self.assertEqual((totals["passing_builds"], totals["optimized_builds"]), (0, 6))
        self.assertEqual(totals["total_graph_rounds"], 246)
        self.assertIsNone(totals["allocation_gpu_hours"])
        for (_, graph, _, rev), row in zip(
            host_series.RUNS, totals["series"], strict=True
        ):
            raw = read(ROOT / "traces" / graph / "raw.json")
            self.assertEqual(row["graph_revision"], rev)
            data = [dict(r) for b in raw["builds"][1:] for r in b["data"]["rounds"]]
            self.assertEqual(len(data), 82)
            med = {k: st.median(r[k] for r in data) for k in data[0]}
            generated = med.pop("generated")
            best = min(med, key=med.__getitem__)
            self.assertEqual(best, row["graph_reference"])
            self.assertAlmostEqual(med[best] / generated, row["ratio"])
            self.assertEqual(
                sum(r[best] > r["generated"] for r in data),
                row["positive_paired_rounds"],
            )
            self.assertFalse(row["graph_qualified"])
            self.assertIsNone(row["graph_payback"]["calls"])
            self.assertIsNone(row["transfer_payback"]["calls"])

    def test_rejects_unrelated_revision_and_dirty_source(self):
        td, _, rev, graph_rev = host_series.RUNS[0]
        for sha, dirty in (
            (graph_rev, False),
            (rev, True),
        ):

            def altered(path, sha=sha, dirty=dirty):
                record = read(path)
                if path == ROOT / "traces" / td / "raw.json":
                    record.update(git_head=sha, clean_checkout=not dirty)
                return record

            with (
                self.subTest(dirty=dirty),
                patch.object(host_series, "read", altered),
                self.assertRaisesRegex(ValueError, "clean checkout"),
            ):
                host_series.summarize()

    def test_checked_ptx_must_match(self):
        def substituted(path):
            record = read(path)
            if path == ROOT / "traces/clean/raw.json":
                record["device_ir"]["build"]["ptx"] = "f" * 64
            return record

        with (
            patch.object(host_series, "read", substituted),
            self.assertRaisesRegex(ValueError, "wrong PTX"),
        ):
            host_series.summarize()
