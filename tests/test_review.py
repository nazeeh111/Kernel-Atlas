"""Regression checks for the second profile's cost and information boundaries."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from atlas.archive import load_panel
from atlas.checks import equivalent
from atlas.core import ROOT
from atlas.experiment import SOURCE, point
from atlas.simulator import DESIGN, Scenario
from followup.audit import continuation, preceding_feedback, preparation
from followup.experiment import SELECTION, read_runs, stats
from followup.recheck import cases


class Review(unittest.TestCase):
    def test_no_summary_only_pass(self):
        with patch("followup.experiment.check", return_value={}):
            with self.assertRaisesRegex(ValueError, "full report"):
                read_runs(SimpleNamespace(modules=None))

    def test_replay_rejects_changed_proposal(self):
        original = load_panel(ROOT / "traces/test/evolution.json.gz")
        changed = copy.deepcopy(original)
        changed["families"][0]["tasks"][0]["history"][0]["code"] = "changed"
        with (
            patch("followup.experiment.check", return_value={"root": "fixture"}),
            patch("followup.experiment.activate"),
            patch("followup.experiment.checked", return_value=set()),
            patch("followup.experiment.execute", return_value=original),
            patch("followup.experiment.load_panel") as panel,
        ):
            from atlas.core import digest

            panel.return_value = {"lock": "fixture", "run": changed, "digest": digest(changed)}
            with self.assertRaisesRegex(ValueError, "code"):
                read_runs(SimpleNamespace(modules=True, traces=ROOT, work=None))

    def test_project_preparation(self):
        out = preparation(SELECTION)
        self.assertEqual(len(out["executions"]), 18)
        total = 0.0
        for item in out["executions"]:
            trace = load_panel(SELECTION / item["file"])["run"]
            total += sum(e["gpu_seconds"] for e in trace["probes"])
            total += sum(
                r["gpu_seconds"]
                for f in trace["families"]
                for r in f["reports"]
                if r["checkpoint"] == 16
            )
        self.assertAlmostEqual(out["development_s"], total)
        self.assertAlmostEqual(out["including_source_once_s"], total + out["source_s"])

    def test_causal_first_use(self):
        run = load_panel(ROOT / "traces/test/evolution.json.gz")
        first = stats(run, 16)
        extra = preceding_feedback(run, 16)
        self.assertAlmostEqual(extra, 43.047528980326405)
        self.assertAlmostEqual(first["marginal_first_seconds"], 69.15396349220131)
        self.assertAlmostEqual(
            first["marginal_first_seconds"], point(run, 16)["marginal_first_seconds"] + extra
        )
        self.assertEqual(preceding_feedback(run, 4), 0)
        self.assertEqual(
            preceding_feedback(load_panel(ROOT / "traces/test/minimal.json.gz"), 16), 0
        )

    def test_continuation_sealed(self):
        run = load_panel(SELECTION / "46117-88-0.json.gz")["run"]
        sc = Scenario("W6600", DESIGN["seed"], load_panel(SOURCE)["calibration"])
        extra = continuation(run, sc)
        total = extra["summary"]
        self.assertEqual(total["prefix_trials"] + total["extra_trials"], 24 * 8)
        self.assertLessEqual(total["harmful_reuses"] + total["invalid_reuses"], total["reuses"])
        self.assertGreater(total["audit_worker_s"], 0)
        for f in run["families"]:
            for t in f["tasks"]:
                t["confirmations"].clear()
                for event in t["history"]:
                    if event["round"] > 8:
                        event["code"] = "future"
        equivalent(extra, continuation(run, sc))

    def test_new_evaluator_seeds(self):
        row = load_panel(SELECTION / "46117-88-0.json.gz")["run"]
        for cap in (4, 8, 16):
            seed, pairs, jobs = cases([row], cap)
            self.assertNotEqual(seed, DESIGN["host_test_seed"] + 100 * cap)
            self.assertGreater(len(pairs), 0)
            self.assertEqual(len(set(j[2] for j in jobs)), len(jobs))
