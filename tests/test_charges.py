"""Exercise the task, worker, and token measures on real stored transcripts."""

import copy
import math
import unittest

from atlas.archive import load_panel
from atlas.core import read
from crossed import charges, frame
from scripts import recount


class CostTest(unittest.TestCase):
    def test_parallel_work_and_cache_pricing(self):
        p, s = frame.DRAWS[0]
        folder, path, _ = frame.locate(p, s, "portfolio")
        run = load_panel(path)
        stages = list(charges.split(run, folder / "receipts"))
        independent = recount.raw_points(p, s, "portfolio")
        self.assertEqual(len(stages), 3)
        for row, workers in stages:
            expected = independent[row["checkpoint"]]
            self.assertAlmostEqual(row["target_worker_s"], expected["gpu_seconds"])
            self.assertEqual(row["logical_tokens"], expected["tokens"])
            self.assertEqual(row["failures"], expected["failures"])
            self.assertGreater(row["worker_ids"], 1)
            self.assertGreater(row["failed_build_s_included"], 0)
            self.assertGreater(row["target_worker_s"], max(r["target_worker_s"] for r in workers))
            self.assertEqual(row["reasoning_in_sampled"], 0)
        total = charges.aggregate([x for x, _ in stages])
        self.assertEqual(total["attempts"], 384)
        self.assertEqual(total["logical_tokens"], stages[2][0]["logical_tokens"])
        self.assertTrue(0 < total["worker_fraction_in_launches"] < 1)
        bad = copy.deepcopy(run)
        bad["families"][0]["tasks"][0]["history"][0]["worker"] = -1
        with self.assertRaises(ValueError):
            list(charges.split(bad, folder / "receipts"))

    def test_reference_fees_and_failure_charge(self):
        cell = (*frame.DRAWS[0], frame.CANDIDATE)
        run = charges.episode(cell, read(frame.LOCK)["root"])
        folder = frame.locate(*cell)[0]
        lines = list(charges.split(run, folder / "receipts"))
        end, workers = lines[-1]
        self.assertEqual(len(workers), 1)
        self.assertEqual(end["attempts"], 97)
        self.assertEqual(end["failures"], 5)
        self.assertEqual(end["calls"], 0)
        self.assertGreater(end["source_s"], end["target_worker_s"])
        self.assertAlmostEqual(math.fsum(r["target_worker_s"] for r in workers), 292.53778028596963)
        self.assertGreater(end["confirmation_build_s"], lines[0][0]["confirmation_build_s"])
        self.assertGreater(end["preparation_s"], 0)

    def test_recovery_is_assigned_only_to_matching_bills(self):
        entry = dict(profile="H100", seed=28517, policy="oe_database", checkpoint=8, tokens=184)
        other = dict(entry, profile="RTX 4090", tokens=600)
        prefix = dict(entry, checkpoint=4)
        events = [entry, other, dict(entry, checkpoint=16, tokens=97)]
        self.assertEqual(charges.apply_extra(prefix, events), 0)
        self.assertEqual(charges.apply_extra(entry, events), 184)
        self.assertEqual(charges.apply_extra(dict(entry, checkpoint=16), events), 281)
        self.assertEqual(charges.apply_extra(dict(entry, seed=12345), events), 0)
        self.assertEqual(charges.apply_extra(dict(other, policy="budgeted"), events), 0)

    def test_historical_recovery_reserves(self):
        from scripts.recovery import bounds

        original = bounds()
        self.assertEqual(len(original["affected"]), 2)
        self.assertEqual(original["reserve_tokens"], 282)
        for row in original["affected"]:
            self.assertEqual(row["with_reserve"], row["reserve_tokens"] + row["logical_tokens"])
