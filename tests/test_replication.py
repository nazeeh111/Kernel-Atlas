"""Exercise the forecast boundary using only development-device observations."""

import copy
import statistics
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import digest
from atlas.policy import Label
from replication.forecast import design, forecast, prefix
from replication.panels import (
    BANK,
    BASE,
    FAMILIES,
    PER,
    SOURCES,
    START,
    TOTAL,
    exact_copy,
    extract,
    name,
    reduce_row,
)
from replication.scoring import loss, ranks, reader, score, tails
from replication.study import (
    check_record,
    make_forecasts,
    purchases,
    report,
    verify_fold,
)


class ExternalForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = {}
        for d in SOURCES:
            for f in FAMILIES:
                t = load_panel(name(BASE / "sources", d, f))
                if len(set(t["keys"])) != TOTAL:
                    raise ValueError("overlapping panels")
                raw[d, f] = dict(t, rows=t["rows"][:PER], keys=t["keys"][:PER])
        cls.source = raw
        cls.plan = design(raw, 0)
        cls.fixture = {f: raw[SOURCES[0], f] for f in FAMILIES}
        cls.available = purchases(cls.plan, lambda f, j: prefix(cls.fixture[f]["rows"][j]))

    def test_folds_and_bills(self):
        for heldout in FAMILIES:
            requested = []

            def buy(f, j):
                self.assertNotEqual(f, heldout)
                self.assertTrue(BANK <= j < START)
                requested.append((f, j))
                return reader(self.available, heldout)(f, j)

            pending = forecast(self.plan, heldout, "familiar", buy)
            self.assertEqual(len(requested), 12)
            data, rows = score(self.fixture, pending)
            self.assertEqual([d["index"] for d in data], list(range(START, PER)))
            self.assertEqual([r["probes"] for r in rows], [0, 0, 6, 6, 0, 0])
            self.assertEqual([r["bank_rows"] for r in rows][:3], [0, 0, 32])
            for row in rows:
                self.assertEqual(row["eligible"] + row["invalid"], 128)
                self.assertEqual(row["probe_s"] > 0, row["probes"] > 0)

    def test_labels_inaccessible(self):
        buy = reader(self.available, "gemm")
        for key in (("gemm", BANK), ("convolution", BANK - 1), ("pnpoly", START), ("gemm", False)):
            with self.assertRaisesRegex(ValueError, "prohibited"):
                buy(*key)

    def test_score_change_cannot_change_forecast(self):
        fake = copy.deepcopy(self.fixture)
        for f in FAMILIES:
            for j, r in enumerate(fake[f]["rows"]):
                if r["status"] == "ok":
                    first = 0 if j >= START else 5
                    for k in range(first, len(r["times_ms"])):
                        r["times_ms"][k] *= 20 if j >= START else 2
        altered = purchases(self.plan, lambda f, j: prefix(fake[f]["rows"][j]))
        equivalent(altered, self.available)
        base = forecast(self.plan, "gemm", "familiar", reader(self.available, "gemm"))
        replica = forecast(self.plan, "gemm", "familiar", reader(altered, "gemm"))
        equivalent(base, replica)
        before, _ = score(self.fixture, base)
        after, _ = score(fake, replica)
        self.assertNotEqual(before[0]["observed"], after[0]["observed"])

    def test_withheld_family_invariant(self):
        buy = reader(self.available, "gemm")
        plan = copy.deepcopy(self.plan)
        for by_op in plan.training.values():
            by_op["gemm"] = [Label(x.arm, -1.5) for x in by_op["gemm"]]
        for condition in ("familiar", "withheld"):
            original = forecast(self.plan, "gemm", condition, buy)
            new = forecast(plan, "gemm", condition, buy)
            self.assertEqual(original == new, condition == "withheld")

    def test_short_stale_and_bad_data(self):
        def sample(t, xs):
            return reduce_row(dict(time=t, times=xs))

        self.assertIsNone(prefix(sample("CompilationFailed", [1.0] * 10)))
        self.assertIsNone(prefix(sample(2.0, [0.0] * 10)))
        self.assertIsNone(tails(sample(1.0, [1.0] * 9)))
        self.assertEqual(prefix(sample(1.5, [1.0] * 5 + [2.0] * 5)), 1.0)
        self.assertEqual(tails(sample(1.5, [1.0] * 5 + [2.0] * 5)), 2.0)

    def test_failed_suffix_is_not_known_in_advance(self):
        for ys in ([1.0] * 9, [1.0] * 9 + [0.0]):
            row = reduce_row(dict(time=1.0, times=ys))
            self.assertAlmostEqual(prefix(row), 1.0)
            self.assertIsNone(tails(row))

    def test_manifest_before_scores_and_raw_before_report(self):
        with TemporaryDirectory() as folder:
            temp = Path(folder)
            with self.assertRaisesRegex(ValueError, "commit predictions"):
                extract(temp, temp, target=True, forecasts=temp)
            with self.assertRaisesRegex(ValueError, "original blobs"):
                report(temp, temp, temp, raw=None)

    def test_reimport_rejects_score_swap(self):
        original = self.fixture["gemm"]
        edited = copy.deepcopy(original)
        values = edited["rows"]
        values[START], values[START + 1] = values[START + 1], values[START]
        with TemporaryDirectory() as d:
            path = Path(d) / "panel.json.gz"
            store_panel(path, edited)
            with self.assertRaisesRegex(ValueError, "reimport differs"):
                exact_copy(path, original)

    def test_empty_purchases_and_changed_forecasts_rejected(self):
        charge = dict(panel=0, root="fixture", bought=self.available)
        folds = make_forecasts(self.plan, self.available)
        record = dict(panel=0, root="fixture", forecasts=folds, charge=digest(charge))
        check_record(record, charge, "fixture", 0)
        bad = copy.deepcopy(record)
        bad["forecasts"][0]["probes"]["greedy"] = []
        with self.assertRaisesRegex(ValueError, "missing or duplicate probe"):
            check_record(bad, charge, "fixture", 0)
        with self.assertRaisesRegex(ValueError, "calibration count"):
            score(self.fixture, bad["forecasts"][0])
        bad = copy.deepcopy(record)
        bad["forecasts"][0]["predictions"][0]["greedy"] += 1.0
        with self.assertRaisesRegex(ValueError, "numeric mismatch"):
            verify_fold(self.source, self.fixture, 0, charge, bad)

    def test_rank_and_penalties(self):
        self.assertEqual(ranks([4, 2, 1, 2]), [3, 1.5, 0, 1.5])
        xs = [(0.0, -1.0), (0.25, 0.0), (0.5, None)]
        rows = [dict(index=i, x=x, observed=y) for i, (x, y) in enumerate(xs)]
        result = loss(rows, "x")
        self.assertAlmostEqual(result["spearman"], 1)
        self.assertTrue(result["invalid_lead"])
        self.assertAlmostEqual(result["mae"], 0.625)
        self.assertAlmostEqual(result["failure_mae"], statistics.fmean([1, 0.25, 2.5]))
