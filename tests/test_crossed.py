"""Exercise the decision and negative paths on immutable original inputs."""

import copy
import math
import unittest
from collections import Counter

from atlas.archive import load_panel
from atlas.core import ROOT
from atlas.experiment import flatten
from challenge.runs import stats
from crossed import comparison, criteria, evidence, readback, rebuild, report
from crossed import frame as f
from scripts import recount


class RawEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile, cls.seed = f.DRAWS[-1]
        cls.path, trace, _ = recount.path_for(cls.profile, cls.seed, "budgeted")
        cls.trajectory = load_panel(trace)["run"]

    def test_reprice_and_first_task(self):
        prices = readback.price(self.trajectory, self.path)
        for cap in f.CAPS:
            p = stats(self.trajectory, cap)
            p["offers"] = len(list(evidence.offers(self.trajectory, cap)))
            readback.check(prices[cap], p)
            self.assertGreater(p["marginal_first_seconds"], p["first_task_attributed_s"])
            self.assertTrue(
                math.isclose(
                    p["cold_first_seconds"] - p["marginal_first_seconds"],
                    recount.source_price(),
                    rel_tol=1e-12,
                )
            )

    def test_tampering(self):
        def attempt(run):
            return next(
                x for b in run["families"] for t in b["tasks"] for x in t["history"] if x["failed"]
            )

        def admission(run):
            return next(e for b in run["families"] for t in b["tasks"] for e in t["confirmations"])

        for change in (
            lambda r: attempt(r).update(compile_s=0.0, gpu_seconds=0.0),
            lambda r: admission(r)["checks"][0]["timing_us"]["vendor"].pop(),
            lambda r: flatten(r, 16)[0].update(split="other"),
            lambda r: flatten(r, 8)[0].update(speed=100.0),
            lambda r: r["families"].pop(),
        ):
            wrong = copy.deepcopy(self.trajectory)
            change(wrong)
            with self.assertRaises(ValueError):
                readback.price(wrong, self.path)

    def test_fixed_seeds_and_boundaries(self):
        selection = sorted({(t, k) for t, k, _ in evidence.offers(self.trajectory, 16)})
        signatures = set()
        for cap, stage in rebuild.STEPS:
            fingerprint, seed, pairs, jobs = rebuild.plan("example", cap, stage, selection)
            self.assertNotIn(seed, signatures)
            signatures.add(seed)
            self.assertEqual(len(jobs), 19 * len(pairs) + len(selection))
            self.assertEqual([(t.id, c) for t, c, *_ in jobs[-len(selection) :]], selection)
            self.assertNotEqual(fingerprint, rebuild.plan("different", cap, stage, selection)[0])
        with self.assertRaises(ValueError):
            rebuild.request(8, "ir", selection + selection)

    def test_original_independent_agents(self):
        # Compare all four at the original Blackwell point without reranking.
        group = {}
        for m in (*f.AGENTS, f.CANDIDATE):
            parent, path, _ = recount.path_for(self.profile, self.seed, m)
            run = load_panel(path)["run"]
            point = stats(run, 16)
            point.update(
                profile=self.profile, seed=self.seed, offers=len(list(evidence.offers(run, 16)))
            )
            readback.check(readback.price(run, parent)[16], point)
            group[m] = point
        from stability.inputs import table

        old = {
            r["agent"]: r
            for r in table(ROOT / "results/challenge/comparisons.csv")
            if int(r["seed"]) == self.seed
        }
        for m in f.AGENTS:
            a, b = group[f.CANDIDATE], group[m]
            paired = comparison.paired(a, b, None)
            self.assertEqual(paired["joint"], old[m]["pass"] == "True")
            self.assertEqual(paired["speed_ratio"], float(old[m]["speed_ratio"]))
            self.assertEqual(paired["worker_ratio"], float(old[m]["worker_ratio"]))
            with self.assertRaises(ValueError):
                comparison.paired(a, dict(b, checkpoint=4), None)


class StrictDecisions(unittest.TestCase):
    def test_strata(self):
        counts = Counter(p for p, _ in f.DRAWS)
        frame = list(comparison.samples(40))
        self.assertEqual(frame, list(comparison.samples(40)))
        self.assertEqual(len(frame), 40)
        for row in frame:
            self.assertEqual(Counter(f.DRAWS[i][0] for i in row), counts)
        self.assertTrue(any(len(set(row)) < 23 for row in frame))

    def test_one_point_only(self):
        a = dict(speed=1.125, accepted=7, gpu_seconds=50, tokens=8, source_seconds=0)
        b = dict(a, gpu_seconds=99, tokens=16)
        c = dict(a, gpu_seconds=100, tokens=15)
        self.assertFalse(criteria.compare(a, b)["joint"])
        self.assertFalse(criteria.compare(a, c)["joint"])
        d = dict(b, gpu_seconds=100)
        self.assertTrue(criteria.compare(a, d)["joint"])
        self.assertFalse(criteria.compare(a, dict(d, speed=math.nextafter(a["speed"], 2)))["joint"])
        for x in (True, -1, None, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                criteria.compare(a, dict(d, tokens=x))

    def test_pairing_and_reselection(self):
        pts = {}
        for p, s in f.DRAWS:
            for m in f.MODES:
                a = dict(
                    profile=p,
                    seed=s,
                    policy=m,
                    checkpoint=16,
                    speed=1.0,
                    accepted=8,
                    gpu_seconds=100,
                    tokens=100,
                    source_seconds=0,
                )
                if m == "minimal" and p == "H100":
                    a["speed"] = 1.10
                if m == "portfolio" and p != "H100":
                    a["speed"] = 1.08
                if m == "budgeted":
                    a.update(gpu_seconds=50, tokens=0, source_seconds=20)
                pts[p, s, m, 16] = a
        checks = comparison.uncertainty(pts, repetitions=35)
        self.assertEqual(checks["draw"]["winner"], "minimal")
        self.assertEqual(checks["profile"]["winner"], "portfolio")
        for k, r in checks.items():
            self.assertEqual(sum(r["reselected_counts"].values()), 35)
            self.assertEqual(r["conditional"][r["winner"]], r["fixed_intervals"])
            self.assertEqual(r["fixed_intervals"]["worker_ratio"], [0.5, 0.5])
            self.assertEqual(r["reselected_intervals"]["token_ratio"], [0, 0])
            self.assertFalse(r["cold"][r["winner"]]["half_time"])
        with self.assertRaises(ValueError):
            comparison.validate_grid(pts)

    def test_app_has_no_finite_payback_at_a_tie(self):
        rows = []
        points = {}
        for p, s in f.DRAWS:
            for m in (f.CANDIDATE, *f.AGENTS):
                rows.append(
                    dict(
                        profile=p,
                        seed=s,
                        policy=m,
                        before_us=4.0,
                        after_us=4.0,
                        steps=[dict(before_us=1.0, after_us=1.0)] * 4,
                        target=report.payback(1.0, 4.0, 4.0),
                        cold=report.payback(2.0, 4.0, 4.0),
                    )
                )
                points[p, s, m, 16] = dict(gpu_seconds=1.0, source_seconds=1.0)
        data, stats = report.applications(rows, points)
        self.assertTrue(all(r["calls_available"] is None for r in data))
        self.assertIsNone(stats[f.CANDIDATE]["calls_1"]["median_all"])
        with self.assertRaises(ValueError):
            report.applications(rows[1:], points)
