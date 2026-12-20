"""Require strict charging, no leaked cancelled outcomes, and reproducible checkpoints."""

import copy
import math
import tempfile
import unittest
from pathlib import Path

from atlas.archive import load_panel
from atlas.core import digest
from crossed import cutoffs as audit
from crossed import deadline as d
from crossed import frame as f
from crossed import optimizer


class Limits(unittest.TestCase):
    def test_single_ns_and_bad_inputs(self):
        self.assertEqual(d.price(0.125), 125000000)
        self.assertEqual(d.price(math.nextafter(0.125, 1)), 125000001)
        self.assertEqual(d.price(0.125, 3), 41666667)
        for limit in (-1, False, 1.5):
            with self.assertRaises(ValueError):
                d.Limit(limit)
        for count in (0, -2, 1.5, True):
            with self.assertRaises(ValueError):
                d.Limit(0, count)
        with self.assertRaises(ValueError):
            d.price(float("nan"))

    def test_interrupted_worker_has_no_observation_or_retry(self):
        worker = d.Worker(d.Limit(125000001))
        replies = []

        def event():
            replies.append("purchase")
            return dict(gpu_seconds=0.125, failed=True)

        self.assertTrue(worker.take("search", 4, "t", "k", event)["failed"])
        self.assertEqual(worker.events[0]["outcome"], "failed")
        with self.assertRaises(d.Expired):
            worker.take("search", 4, "t", "j", event)
        self.assertEqual(worker.spent, worker.limit.worker_ns)
        self.assertEqual(worker.events[-1]["paid_ns"], 1)
        self.assertNotIn("raw", worker.events[-1])
        with self.assertRaises(ValueError):
            worker.take("search", 4, "t", "q", event)
        self.assertEqual(len(replies), 2)

    def test_exact_last_debit_exhausts_next_before_call(self):
        worker = d.Worker(d.Limit(125000000))
        worker.take("setup", 0, "t", "vendor", lambda: dict(gpu_seconds=0.125))
        with self.assertRaises(d.Expired):
            worker.take("setup", 0, "t", "compiled", self.fail)
        self.assertEqual(worker.stopped["reason"], "exhausted")
        self.assertEqual(len(worker.events), 1)


class OriginalSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p, s = f.DRAWS[0]
        cls.seed = s
        cls.record = load_panel(f.locate(p, s, f.CANDIDATE)[1])["run"]

    def check(self, limit):
        trial = d.simulate(optimizer.scenario(optimizer.STANDARD, self.seed), limit)
        audit.match(trial, self.record, limit)
        return trial

    def test_per_task_limit_can_stop_first(self):
        sc = optimizer.scenario(optimizer.STANDARD, self.seed)
        measured = sc.observe

        def long_measurement(task, arm):
            label, event = measured(task, arm)
            return label, dict(event, gpu_seconds=40.0)

        sc.observe = long_measurement
        limit = d.Limit(1000 * d.NS)
        trial = d.simulate(sc, limit)
        bill = trial["receipt"]
        self.assertEqual(bill["stopped"]["reason"], "task limit interrupted")
        self.assertEqual(bill["returned_cap"], 0)
        self.assertLess(bill["paid_ns"], limit.worker_ns)
        self.assertNotIn("raw", trial["events"][-1])
        offender = bill["stopped"]["task"]
        self.assertEqual(
            sum(x["paid_ns"] for x in trial["events"] if x["task"] == offender), 32 * d.NS
        )
        with self.assertRaisesRegex(ValueError, "outside task budget"):
            d.runs.budgeted(sc, d.runs.chosen())

    def test_summary_does_not_hide_required_cold_price(self):
        limit = d.Limit(283 * d.NS, 1)
        blocked = self.check(limit)
        row = audit.compare(
            "P",
            1,
            "minimal",
            dict(speed=1.02, accepted=2, gpu_seconds=566, tokens=12),
            "half_of_fixed_agent",
            blocked,
            {},
        )
        self.assertEqual(row["paid_archive_ns"], 0)
        self.assertEqual(row["required_archive_ns"], d.price(self.record["source_s"]))
        self.assertGreater(row["required_archive_ns"], row["limit_ns"])
        self.assertFalse(row["joint"])

    def test_charge_cut_at_final_gate(self):
        limit = d.Limit(283 * d.NS)
        real = self.check(limit)
        bill = real["receipt"]
        self.assertEqual(bill["returned_cap"], 8)
        self.assertEqual(bill["paid_ns"], limit.worker_ns)
        self.assertGreater(bill["after_checkpoint_ns"], 59 * d.NS)
        self.assertEqual(bill["stopped"]["phase"], "confirmation")
        self.assertNotIn("raw", real["events"][-1])
        self.assertEqual(real["decisions"], real["checkpoints"][-1]["decisions"])
        bad = copy.deepcopy(real)
        bad["events"][-1]["raw"] = {"leaked": True}
        with self.assertRaises(ValueError):
            audit.match(bad, self.record, limit)
        bad = copy.deepcopy(real)
        bad["receipt"]["paid_ns"] -= 1
        with self.assertRaises(ValueError):
            audit.match(bad, self.record, limit)

    def test_boundary_at_final_ns(self):
        parent = audit.reference(self.record, d.Limit(1000 * d.NS))
        cost = parent["receipt"]["paid_ns"]
        full = self.check(d.Limit(cost))
        self.assertEqual(digest(full["decisions"]), digest(parent["decisions"]))
        self.assertEqual(full["receipt"]["returned_cap"], 16)
        self.assertIsNone(full["receipt"]["stopped"])
        just_short = self.check(d.Limit(cost - 1))
        self.assertEqual(just_short["receipt"]["returned_cap"], 8)
        self.assertEqual(just_short["receipt"]["paid_ns"], cost - 1)

    def test_charge_archive_or_block_before_search(self):
        self.assertEqual(self.check(d.Limit(0))["events"], [])
        cost = d.price(self.record["source_s"], 10)
        skipped = self.check(d.Limit(cost - 1, 10))
        self.assertEqual(skipped["receipt"]["paid_ns"], 0)
        started = self.check(d.Limit(cost, 10))
        self.assertEqual(started["receipt"]["paid_archive_ns"], cost)
        self.assertEqual(started["receipt"]["returned_cap"], 0)
        self.assertEqual(started["receipt"]["speed"], 1)
        self.assertEqual(started["receipt"]["accepted"], 0)
        self.assertEqual(len(d.export_files(started)[1]), 0)

    def test_verify_tampered_fallback(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "stub"
            bill = d.generate(optimizer.STANDARD, self.seed, d.Limit(17), path)
            self.assertEqual(d.verify(path), bill)
            with (path / "decisions.csv").open("a") as dst:
                dst.write("wrong output")
            with self.assertRaises(ValueError):
                d.verify(path)
