"""Pre-purchase checks on live request structure and genuine archived token counts."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from atlas.core import ROOT, file_hash, read
from physical import budget
from scripts import audit_cost, batch


def interval(worker, start, stop):
    return {"worker": worker, "start_ns": start, "end_ns": stop}


def call(i, prompt, completion, reasoning=0, state="completed"):
    return {
        "id": str(i),
        "input": prompt,
        "sampled": completion,
        "reasoning_in_sampled": reasoning,
        "outcome": state,
    }


class Allowance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = read(ROOT / "examples/batch-one.json")
        cls.proposal = batch.step(cls.document)
        cls.header = budget.blank(cls.document, cls.proposal)

    def statement(self):
        request = copy.deepcopy(self.header)
        floor = budget.known_floor(self.document)
        limit = floor + 100_000
        # Exact half of each integer budget, rounded down if necessary.
        request["reference"].update(
            method="metered example",
            point="fixture-16",
            allocations=[interval("one", 0, limit), interval("two", 0, limit + 1)],
            inference=[call(10, 12, 9, 7)],
        )
        request["paid"].update(
            allocations=[interval("slot", 0, floor)],
            inference=[call(11, 2, 2, 1, "failed"), call(12, 1, 1, 0, "replayed")],
        )
        request["next_max"].update(worker_ns=74000, tokens=3)
        request["reserved"].update(worker_ns=26000, tokens=1)
        return request

    def check(self, q):
        return budget.inspect(self.document, self.proposal, q)

    def test_integer_ceiling_and_real_output(self):
        m = self.statement()
        decision, _ = budget.plan(self.document, m)
        result = decision["budget"]
        self.assertTrue(result["fits"])
        self.assertIsNone(result["physical_savings_verified"])
        self.assertEqual(result["paid_model"]["total"], 6)
        self.assertEqual(result["paid_model"]["failed_or_abandoned"], 1)
        self.assertEqual(result["paid_model"]["replayed"], 1)
        self.assertEqual(result["paid_model"]["reasoning_in_sampled"], 1)
        self.assertEqual(decision["next"], self.proposal["next"])
        self.assertEqual(decision["gpu_action"], "keep")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            batch.output(Path(d), decision)
            p = decision["next"]
            self.assertEqual(file_hash(Path(d) / p["filename"]), p["sha256"])
        for field in ("tokens", "worker_ns"):
            over = copy.deepcopy(m)
            over["reserved"][field] += 1
            self.assertFalse(self.check(over)["fits"])
            self.assertEqual(self.check(over)["resources"][field]["headroom"], -1)
        refused, _ = budget.plan(self.document, over)
        self.assertIsNone(refused["next"])
        self.assertEqual(refused["phase"], "withheld")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            batch.output(Path(d), refused)
            self.assertFalse(list(Path(d).glob("*.cu")))

    def test_no_spending_on_unpriced_work(self):
        missing, template = budget.plan(self.document)
        self.assertEqual(template, self.header)
        self.assertIsNone(missing["next"])
        self.assertFalse(missing["budget"]["fits"])
        for obj, field in (
            ("next_max", "tokens"),
            ("reserved", "worker_ns"),
            ("paid", "inference"),
            ("reference", "allocations"),
            ("reference", "method"),
            ("paid", "allocations"),
        ):
            x = self.statement()
            x[obj][field] = None
            self.assertFalse(self.check(x)["fits"])
        unknown = self.statement()
        unknown["paid"]["inference"][0]["reasoning_in_sampled"] = None
        self.assertFalse(self.check(unknown)["fits"])
        short = self.statement()
        short["paid"]["allocations"][0]["end_ns"] -= 1
        with self.assertRaises(ValueError):
            self.check(short)

    def test_no_cross_point_mix_or_partial_receipts(self):
        for key in ("schema", "ticket", "policy", "prefix"):
            x = self.statement()
            x[key] = True
            with self.assertRaises(ValueError):
                self.check(x)
        for key, val in (("scope", "other-suite"), ("cap", 8), ("cap", 16.0)):
            x = self.statement()
            x["reference"][key] = val
            with self.assertRaises(ValueError):
                self.check(x)
        for bad in (True, 0, -1, 3.4, "7"):
            x = self.statement()
            x["next_max"]["worker_ns"] = bad
            with self.assertRaises(ValueError):
                self.check(x)
        x = self.statement()
        x["paid"]["inference"].append(x["paid"]["inference"][0])
        with self.assertRaises(ValueError):
            self.check(x)
        x = self.statement()
        x["reference"]["inference"][0]["reasoning_in_sampled"] = 10
        with self.assertRaises(ValueError):
            self.check(x)

    def test_overlapping_workers_and_adjacent_intervals(self):
        channels = [
            interval("a", 100, 120),
            interval("b", 95, 160),
            interval("a", 90, 100),
        ]
        self.assertEqual(budget.allocated(channels), 95)
        with self.assertRaises(ValueError):
            budget.allocated([*channels, interval("a", 115, 122)])
        with self.assertRaises(ValueError):
            budget.allocated([interval("x", 0, None)])
        self.assertEqual(
            budget.known_floor({"setup_s": 0.1, "history": [{"duration_s": 0.2}]}),
            300000000,
        )
        self.assertEqual(
            budget.known_floor({"setup_s": 0.1, "history": [{"duration_s": 1.0e-20}]}),
            100000001,
        )

    def test_original_engine_usage_does_not_establish_device_price(self):
        folder = ROOT / "traces/inference-check"
        ledger = read(folder / "journal.json")
        charges = []
        for entry in ledger["events"]:
            actual = audit_cost.recount(
                read(folder / "receipts" / (entry["key"] + ".json"))
            )
            charges.append(
                call(
                    entry["index"],
                    actual["input"],
                    actual["output_including_eos"],
                    actual["reasoning"],
                )
            )
        usage = budget.inference(charges)
        self.assertEqual((usage["calls"], usage["total"]), (88, 12358))
        self.assertIsNone(budget.allocated(None))
