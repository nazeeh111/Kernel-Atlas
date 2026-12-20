"""The completion can only evaluate the forty-nine missing cells."""

import unittest
from collections import Counter

from atlas.core import read
from challenge.journal import reconcile
from crossed import frame as f
from crossed.collect import execute, metered, order
from scripts import recount
from scripts.strongest import uses
from stability import inputs


class Completion(unittest.TestCase):
    def test_grid(self):
        old = set(f.cells(additions=False))
        add = set(order())
        self.assertEqual((len(old), len(add), len(old & add)), (342, 49, 0))
        self.assertEqual(old | add, set(f.cells()))
        self.assertEqual(
            Counter(m for _, _, m in add),
            dict(allocation=12, budgeted=15, kt_mls=11, oe_database=11),
        )
        self.assertEqual(len({f.locate(*x)[1] for x in f.cells()}), 391)
        self.assertFalse(any(p in f.PROFILES[2:] for p, _, _ in add))
        self.assertEqual(order()[-11:], [x for x in order() if x[2] == "oe_database"])

    def test_no_overwrite(self):
        for cell in (
            ("H100", recount.CONFIG["target_seed"], "oe_database"),
            (*f.DRAWS[-1], "budgeted"),
            ("RTX 4090", 0, "budgeted"),
            (*f.DRAWS[0], "unknown"),
        ):
            with self.assertRaises(ValueError):
                execute(*cell, None)

    def test_completeness(self):
        rows = [x for x in inputs.table(inputs.POINTS) if x["archive"] == "available"]
        f.check_frame(rows)
        with self.assertRaises(ValueError):
            f.check_frame([rows[0], *rows[:-1]])
        with self.assertRaises(ValueError):
            f.check_frame(rows[1:])
        self.assertEqual(f.CAPS, tuple(recount.CONFIG["checkpoints"]))

    def test_no_finite_count(self):
        b = dict(worker=100, setup=0)
        self.assertEqual(uses(dict(worker=48, setup=20), b), 10)
        self.assertIsNone(uses(dict(worker=50, setup=20), b))
        self.assertEqual(uses(dict(worker=50, setup=0), b), 1)

    def test_known_runtime_does_not_erase_unmetered_start(self):
        import tempfile
        from pathlib import Path

        from atlas.core import save
        from challenge.runs import BASE

        first = read(BASE / "inference.json")["events"][0]
        name = first["key"] + ".json"
        receipt = read(BASE / "receipts" / name)
        key = tuple(first[k] for k in ("device", "seed", "policy", "key"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save(path / name, receipt)
            log = dict(root="local", empty_at_start=True, events=[first])
            self.assertTrue(metered(reconcile(log, "local", path, [key])))
            log["events"] = [
                dict(first, outcome="failed"),
                dict(first, index=1),
                dict(first, index=2, cache_hit=True),
            ]
            bill = reconcile(log, "local", path, [key])
            self.assertFalse(metered(bill))
            self.assertEqual(bill["token_reserve"], receipt["usage"]["input"] + 3)
            self.assertEqual(bill["missing_runtime"], 0)
            self.assertEqual(bill["calls_replayed_after_restart"], 1)
            self.assertEqual(bill["measured_tokens"], receipt["usage"]["total"])

    def test_prices_and_identity(self):
        from crossed.criteria import average, compare, effects, winner

        a = dict(speed=1.0, accepted=9, source_seconds=20, gpu_seconds=48, tokens=0)
        b = dict(a, source_seconds=0, gpu_seconds=100, tokens=100)
        self.assertTrue(compare(a, b)["joint"])
        self.assertTrue(compare(a, b, 10)["joint"])
        self.assertFalse(compare(a, b, 9)["joint"])
        self.assertFalse(compare(a, b, 1)["joint"])
        self.assertIsNone(effects(a, a)["token_ratio"])
        self.assertFalse(compare(dict(a, tokens=1), dict(b, tokens=0))["half_tokens"])
        by = {"A": [], "B": []}
        for profile, _ in f.DRAWS:
            by["A"].append(dict(a, profile=profile, speed=1.10 if profile == "H100" else 1.0))
            by["B"].append(dict(b, profile=profile, speed=1.0 if profile == "H100" else 1.08))
        for equal, expect in ((False, "A"), (True, "B")):
            group = {k: average(v, equal_profiles=equal) for k, v in by.items()}
            self.assertEqual(winner(group, ("A", "B")), expect)
        self.assertEqual(winner({"A": a, "B": a}, ("B", "A")), "B")
        self.assertEqual(winner({"A": a, "B": dict(a, accepted=10)}, ("A", "B")), "B")
