"""A regenerated receipt can have a different wall time but must account for every sample."""

from __future__ import annotations

import copy
import unittest
from collections import Counter

from atlas.archive import load_panel
from atlas.core import ROOT, read
from scripts import audit_cost, reinfer


class ModelAccounting(unittest.TestCase):
    def test_recount_original_context(self):
        for phase, expected in (("development", 6201), ("test", 6157)):
            paid = Counter()
            seen = set()
            for policy in reinfer.POLICIES:
                folder = ROOT / "traces" / phase
                episode = load_panel(folder / (policy + ".json.gz"))
                for fam in episode["families"]:
                    for call in fam["requests"]:
                        receipt = read(folder / "receipts" / (call["key"] + ".json"))
                        self.assertNotIn(call["key"], seen)
                        seen.add(call["key"])
                        usage = audit_cost.recount(receipt)
                        self.assertEqual(usage["total"], call["tokens"])
                        paid.update(usage)
            self.assertEqual(len(seen), 44)
            self.assertEqual(paid["total"], expected)
            self.assertEqual(
                paid["total"], paid["input"] + paid["output_including_eos"]
            )

    def test_actual_second_meter(self):
        got = audit_cost.rollup(audit_cost.DEFAULT)
        self.assertEqual(got, read(ROOT / "results/replication-costs.json"))
        cost = got["audit"]
        self.assertEqual(cost["executions"], 88)
        self.assertEqual(
            cost["completed_cache_events"] + cost["failed_or_interrupted"], 0
        )
        self.assertTrue(cost["identical_except_cpu_clock"])
        self.assertEqual(
            cost["charges"],
            {
                "input": 12182,
                "output_including_eos": 176,
                "total": 12358,
                "reasoning": 0,
            },
        )
        both = got["combined_successful_executions"]
        self.assertEqual(
            (both["calls"], both["total"], both["total_plus_reserve"]),
            (976, 155212, 155494),
        )
        self.assertIsNone(got["allocation_gpu_hours"])
        self.assertIsNone(got["verified_physical_savings"])
        log = read(audit_cost.DEFAULT / "journal.json")
        # Same request and metered outputs, physically separate inference.
        for event in log["events"]:
            scope = {"W6600": "development", "H100": "test"}[event["device"]]
            name = "receipts/" + event["key"] + ".json"
            old = read(ROOT / "traces" / scope / name)
            new = read(audit_cost.DEFAULT / name)
            for k in ("query", "usage", "answer"):
                self.assertEqual(old[k], new[k])
            self.assertNotEqual(old["elapsed_s"], new["elapsed_s"])

    def test_changes_detected(self):
        folder = ROOT / "traces/test"
        run = load_panel(folder / "minimal.json.gz")
        event = run["families"][0]["requests"][0]
        receipt = read(folder / "receipts" / (event["key"] + ".json"))
        for action in ("drop", "input", "extra", "charge", "key", "reasoning"):
            r = copy.deepcopy(receipt)
            if action == "drop":
                r["meter_log"] = ""
            if action == "input":
                r["query"]["prompt"] += " "
            if action == "extra":
                r["meter_log"] = r["meter_log"] + "\n" + r["meter_log"]
            if action == "charge":
                r["usage"]["total"] -= 1
            if action == "key":
                r["key"] = "0" * 64
            if action == "reasoning":
                r["usage"]["reasoning"] = None
            with self.assertRaises(ValueError):
                audit_cost.recount(r)

        baseline = reinfer.normalized(run)
        event["elapsed_s"] += 0.4
        self.assertEqual(baseline, reinfer.normalized(run))
        event["tokens"] += 1
        self.assertNotEqual(baseline, reinfer.normalized(run))
