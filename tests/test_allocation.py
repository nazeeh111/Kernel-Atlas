import copy
import unittest

from atlas.archive import load_panel
from atlas.core import ROOT, Task, read
from atlas.policy import Device, Label, Prior, arms
from followup.allocation import Plan, acquisition, propose
from followup.evaluate import check_run, first_charge
from followup.experiment import AGENTS, MODES, comparisons
from scripts.application import summarize
from scripts.retime import summarize as retime


class Allocation(unittest.TestCase):
    def setUp(self):
        self.tasks = [Task("bias_relu", 8, 5), Task("bias_relu", 17, 17)]
        self.prior = Prior({}, Device("unknown", "NVIDIA", 1000, 40, 32), "scratch")
        self.plan = Plan(7, 0.08)

    def test_independent_task_purchase_before_early_stop(self):
        calls = []

        def fail(t, a):
            calls.append((t.id, a.code))
            return None

        run = propose(self.tasks, self.prior, [], self.plan, fail, (4, 8))
        self.assertEqual([v[0] for v in calls[:2]], [t.id for t in self.tasks[::-1]])
        self.assertEqual(len(set(calls)), len(calls))
        self.assertEqual(len(calls), 7)
        self.assertEqual(run["deployment"], "keep")
        self.assertEqual([e["spent"] for e in run["checkpoints"]], [4, 7])

    def test_earlier_shapes_inform_later_shapes(self):
        run = propose(self.tasks, self.prior, [], self.plan, lambda t, a: Label(a, 0.3), (4, 8))
        self.assertEqual([e["prior_count"] for e in run["path"]], list(range(len(run["path"]))))
        self.assertGreater(acquisition(0.3, 0.1, 0, 0.03), acquisition(0.3, 0.1, 0.32, 0.03))

    def test_no_label_mismatch(self):
        datum = Label(arms(self.tasks[0])[0], 0.25)
        with self.assertRaisesRegex(ValueError, "calibration"):
            propose(self.tasks, self.prior, [datum], self.plan, lambda *_: None)
        with self.assertRaisesRegex(ValueError, "identity"):
            propose(self.tasks, self.prior, [], self.plan, lambda *_: datum)

    def test_coverage_and_token_joint(self):
        self.assertEqual(len(MODES), 16)
        self.assertEqual(len(set(AGENTS)), 4)
        a = dict(speed=1.01, coverage=0.25, gpu_seconds=12, tokens=0, source_seconds=40)
        b = dict(speed=1.01, coverage=0.25, gpu_seconds=30, tokens=0, source_seconds=0)
        score = comparisons(a, b)
        self.assertIsNone(score["token_ratio"])
        self.assertTrue(score["marginal"]["pass"])
        self.assertEqual(score["min_reuses_for_half_gpu"], 14)
        self.assertFalse(score["cold"]["pass"])
        self.assertFalse(comparisons(a, dict(b, coverage=0.26))["marginal"]["pass"])

    def test_first_charge_and_binding(self):
        path = ROOT / "traces/selection/46117-88-0.json.gz"
        run = load_panel(path)["run"]
        check_run(run)
        row = first_charge(run, 8)
        self.assertAlmostEqual(row["cold"] - row["marginal"], run["source_s"])
        self.assertGreater(row["marginal"], sum(t["gpu_seconds"] for t in run["probes"]))
        run["allocation"]["path"][0]["task"] = "wrong"
        with self.assertRaises(ValueError):
            check_run(run)


class CheckGraph(unittest.TestCase):
    def test_end_to_end(self):
        evidence = read(ROOT / "traces/application/raw.json")
        result = summarize(evidence)
        self.assertEqual(result, read(ROOT / "traces/application/payback.json"))
        self.assertTrue(result["clean_checkout"])
        self.assertEqual(result["pooled"]["pairs"], 82)
        for key in ("cells", "inputs_intact", "rounds", "error_over_bound"):
            changed = copy.deepcopy(evidence)
            changed["builds"][2]["data"][key] = 0 if key in ("cells", "inputs_intact") else []
            with self.assertRaises(ValueError):
                summarize(changed)

    def test_extra_simulation_identity(self):
        raw = load_panel(ROOT / "traces/retime.json.gz")
        result = retime(raw)
        self.assertEqual(result, read(ROOT / "results/diagnostics/retime.json"))
        self.assertEqual(result["overlap"], 7)
        self.assertEqual(result["identical"], 4)
