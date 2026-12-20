"""Cost sensitivity changes successful repeat prices only."""

from __future__ import annotations

from argparse import ArgumentTypeError
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from atlas.core import ROOT, read
from crossed import build_reuse as br
from crossed.evidence import episode
from crossed.frame import DRAWS


def trial(i, *, worker=0, failed=False, price=1, op="gemm", cap=4):
    return dict(
        task=f"{op}-{i}x16x1-s1",
        code="b128w4s",
        worker=worker,
        failed=failed,
        compile_s=price,
        round=cap,
    )


def stub(bill, eligible, archive, score):
    return dict(
        worker_s=F(bill),
        repeat_s=F(eligible),
        min_repeat_s=F(eligible),
        max_repeat_s=F(eligible),
        speed=score,
        source_s=F(archive),
        tokens=0,
        admitted=1,
    )


class BuildReuse(TestCase):
    def test_failure_never_seeds_or_hits(self):
        events = [
            trial(1, failed=True, price=11),
            trial(2, price=5),
            trial(3, failed=True, price=7),
            trial(4, price=3),
            trial(5, price=13, op="distance"),
        ]
        s = br.eligible(events, "shared")
        self.assertEqual((s["paid_first"], s["repeats"], s["repeat_s"]), (2, 1, 3))
        self.assertEqual((s["min_repeat_s"], s["max_repeat_s"]), (3, 5))
        self.assertEqual(br.eligible(events[:1], "worker")["repeat_s"], 0)

    def test_private_caches_do_not_share(self):
        events = [trial(1, worker=0), trial(2, worker=1, price=2), trial(3, worker=0, price=3)]
        self.assertEqual(br.eligible(events, "worker")["repeat_s"], 3)
        self.assertEqual(br.eligible(events, "shared")["repeat_s"], 5)
        with self.assertRaises(ValueError):
            br.eligible(events, "oracle")

    def test_bounds_over_orderings_respect_checkpoint(self):
        first = [trial(1, price=2), trial(2, price=4), trial(3, price=5)]
        later = trial(4, price=12, cap=8)
        values = [br.eligible([*p, later], "shared") for p in permutations(first)]
        self.assertEqual({x["repeat_s"] for x in values}, {18, 19, 21})
        self.assertTrue(all(x["min_repeat_s"] == 18 and x["max_repeat_s"] == 21 for x in values))
        with self.assertRaises(ValueError):
            br.eligible([later, *first], "worker")

    def test_half_time_includes_exact_tie(self):
        a = stub(5, 1, 2, 2)
        b = stub(12, 5, 0, 1)
        limit = br.half_limit(a, b)
        self.assertEqual(limit, F(2, 3))
        self.assertEqual(br.compare(a, b, 0)["min_archive_uses"], 2)
        self.assertIsNone(br.compare(a, b, limit)["min_archive_uses"])
        self.assertTrue(br.compare(a, b, limit)["joint"])
        self.assertFalse(br.compare(a, b, limit + F(1, 10**12))["joint"])
        self.assertFalse(br.compare(a, dict(b, tokens=6), 1)["worker_pass"])
        self.assertFalse(br.compare(dict(a, tokens=1), b, 0)["joint"])
        self.assertFalse(br.compare(a, dict(b, admitted=2), 0)["joint"])
        self.assertEqual(br.half_limit(a, stub(12, 1, 0, 1)), 1)
        for h in (-1, F(10001, 10000)):
            with self.assertRaises(ValueError):
                br.compare(a, b, h)

    def test_no_finite_threshold_survives_csv_roundtrip(self):
        a = stub(5, 1, 2, 2)
        b = stub(12, 5, 0, 1)
        result = br.compare(a, b, 1)
        self.assertIsNone(result["min_archive_uses"])
        self.assertEqual(br.fraction(result["exact_boundary"]), F(2, 3))
        self.assertTrue(br.compare(a, b, br.fraction(result["exact_boundary"]))["worker_pass"])
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            br.table(out / "charges.csv", [a, b])
            br.table(out / "pairs.csv", [result])
            br.check_tables(out, [a, b], [result])
            with self.assertRaises(ValueError):
                br.check_tables(out, [a, b], [dict(result, min_archive_uses=0)])
        for bad in ("1/0", "nan", "-inf"):
            with self.assertRaises(ArgumentTypeError):
                br.fraction(bad)

    def test_raw_simulation_checks_submission_order(self):
        root = read(ROOT / "crossed/lock.json")["root"]
        for mode in br.PAIR:
            run = episode((*DRAWS[0], mode), root)
            events = br.ordered(run)
            shared = br.eligible(events, "shared")
            private = br.eligible(events, "worker")
            self.assertGreater(shared["repeats"], 0)
            self.assertGreaterEqual(shared["repeat_s"], private["repeat_s"])
            if mode == "budgeted":
                self.assertEqual(events[0]["sequence"], 0)
                self.assertEqual(private, shared)
                run["allocation"]["path"][0]["task"] = "different"
            else:
                self.assertEqual(len(events), 24 * 16)
                self.assertGreater(shared["repeats"], private["repeats"])
                events[0]["worker"] = 1
            with self.assertRaises(ValueError):
                br.ordered(run)
