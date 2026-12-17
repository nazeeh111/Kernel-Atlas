import copy
import unittest

from atlas.archive import load_panel
from atlas.checks import equivalent, validate_accounting, verify_cases, verify_grid
from atlas.core import OPS, ROOT, SCHEDULES, read
from atlas.experiment import point
from atlas.host import hidden
from atlas.policy import Prior, arms
from atlas.replay import prediction_rows, scratch_continuation
from atlas.search import calibrate, get_prior, run_family
from atlas.simulator import DESIGN, Scenario, load_tasks, source_labels


class TestAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = load_panel(ROOT / "traces/source.json.gz")
        cls.sc = Scenario("W6600", DESIGN["seed"], cls.src["calibration"])
        prior = get_prior(source_labels(cls.src), cls.sc.device, "autotune")
        cls.trace = dict(policy="autotune", source_s=0.0, probes=[], families=[])
        for op in OPS:
            cls.trace["families"].append(
                run_family(
                    cls.sc,
                    "autotune",
                    [t for t in load_tasks("test") if t.op == op],
                    prior,
                    [],
                    None,
                    DESIGN["seed"],
                )
            )

    def test_independent_reprice(self):
        validate_accounting(self.trace)
        for cap in DESIGN["checkpoints"]:
            row = point(self.trace, cap)
            self.assertEqual(row["tokens"], 0)
            self.assertEqual(row["count"], 24)
        bad = copy.deepcopy(self.trace)
        bad["families"][0]["tasks"][0]["history"][0]["gpu_seconds"] = 0.0
        with self.assertRaises(ValueError):
            validate_accounting(bad)
        stale = copy.deepcopy(self.trace)
        task = next(t for f in stale["families"] for t in f["tasks"] if t["confirmations"])
        task["confirmations"][0]["checks"][1]["timing_us"].pop("vendor")
        with self.assertRaises(ValueError):
            validate_accounting(stale)

    def test_forecast_collision(self):
        prior = Prior(source_labels(self.src), self.sc.device)
        labels, events = calibrate(self.sc, prior, "atlas")
        lookup = {t.id: t for t in load_tasks("probes")}
        with self.assertRaises(ValueError):
            prediction_rows(arms(lookup[labels[0].arm.task]), prior, prior, labels, lambda a: 0)
        self.assertFalse({t.id for t in load_tasks("test")} & set(lookup))

    def test_grid_tamper(self):
        self.assertEqual(verify_grid(), 1260)
        r = read(ROOT / "traces/grid/gemm.json")
        r["cases"][0]["dispatch"] += 1
        with self.assertRaises(ValueError):
            verify_cases(r["cases"], hidden([("gemm", k) for k in SCHEDULES], 2491), sanitized=True)

    def test_identity_and_no_cast(self):
        with self.assertRaises(ValueError):
            equivalent({"checked": True}, {"checked": 1})
        with self.assertRaises(ValueError):
            equivalent({"n": 1}, {"n": 1, "winner": True})

    def test_discard_unsupported_prior(self):
        prior = Prior(source_labels(self.src), self.sc.device)
        self.assertTrue(prior.supports(arms(load_tasks("test")[0])[0]))
        self.assertFalse(Prior({}, self.sc.device).supports(arms(load_tasks("test")[0])[0]))
        panel = dict(
            rows=[dict(time_ms=2.0, times_ms=[2.0] * 32)] * 16
            + [dict(time_ms=1.0, times_ms=[1.0] * 32)] * 32
        )
        events = [dict(i=i + 16, status="ok", ratio=2.0, trace_s=1.0) for i in range(32)]
        branch = scratch_continuation(panel, "atlas", dict(seed=0, trials=events))
        self.assertEqual(len(branch["trials"]), 5)
        self.assertTrue(all(row["trace_s"] == 5 for row in branch["results"]))
        self.assertTrue(all(row["speed"] == 2 for row in branch["results"]))
