"""Only incomplete attempts incur the conservative supplementary worker reserve."""

import unittest

from crossed import reserve


class Reserve(unittest.TestCase):
    def test_only_missing_receipts(self):
        events = [
            dict(state=state, job=dict(index=i, worker_ns=c))
            for i, c, state in (
                (0, 5, "complete"),
                (1, 9, "interrupted"),
                (1, 9, "failed"),
                (1, 9, "recovered"),
            )
        ]
        summary = dict(
            attempts={x["state"]: 1 for x in events},
            runs=2,
            modeled_worker_ns=10,
            known_cpu_wall_s=3.0,
            unknown_remainders=2,
        )
        actual = reserve.totals(dict(events=events), summary)
        self.assertEqual(actual["reserved_worker_ns"], 18)
        self.assertEqual(actual["upper_worker_ns"], 28)
        self.assertEqual(actual["missing_host_remainders"], 2)
        with self.assertRaises(ValueError):
            reserve.totals(dict(events=events[1:]), summary)

    def test_campaign(self):
        out = reserve.verify(reserve.read(reserve.cutoffs.RESULTS / "summary.json"))
        self.assertEqual(out["completed"], 115)
        self.assertEqual(out["reserved_worker_ns"], 321971967106)
        self.assertEqual(out["upper_worker_ns"], 27159730164701)
        self.assertIsNone(out["physical_gpu_hours"])
