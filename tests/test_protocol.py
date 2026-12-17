import math
import statistics as st
import unittest
from dataclasses import replace
from unittest.mock import patch

from atlas.archive import (
    DEVICES,
    REFERENCES,
    complete,
    incumbent,
    load_panel,
    prefix_ok,
)
from atlas.core import OPS, ROOT, SCHEDULES, Task
from atlas.cuda import optimize
from atlas.experiment import point
from atlas.metrics import compare
from atlas.model import parse_meter, request, validate
from atlas.policy import Arm, Label, Posterior, Prior, arms
from atlas.replay import judge
from atlas.search import calibrate
from atlas.simulator import Scenario, load_tasks

SYNTHETIC = dict(compile_s=[1.0], invalid_fraction=0.0, median_absolute_relative_deviation=0.015)


class Review(unittest.TestCase):
    def setUp(self):
        self.sc = Scenario("W6600", 46117, SYNTHETIC)

    def test_distinct_setup_charges(self):
        prior = Prior({}, DEVICES["W6600"])
        for mode in ["atlas", "fixed"]:
            _, events = calibrate(self.sc, prior, mode)
            self.assertEqual(len({r["task"] for r in events}), 3)
            self.assertEqual(sum(e["setup_s"] for e in events), 6)
            self.assertGreater(sum(e["gpu_seconds"] for e in events), 12)
        self.assertEqual(calibrate(self.sc, prior, "scratch"), ([], []))

    def test_populations_not_clones(self):
        task = load_tasks("test")[0]
        a, b = arms(task)[:2]
        first = self.sc.observe(task, a)[1]["timing_us"]["generated"]
        second = self.sc.observe(task, b)[1]["timing_us"]["generated"]
        self.assertEqual(first, self.sc.observe(task, a)[1]["timing_us"]["generated"])
        self.assertGreater(st.pstdev(math.log(x / y) for x, y in zip(first, second)), 1e-6)

    def test_no_suffix_leak(self):
        def row(t):
            return dict(time_ms=t, status="ok", times_ms=[t] * 32)

        panel = dict(rows=[row(1.0)] + [row(2.0) for _ in range(REFERENCES - 1)] + [row(1.5)])
        self.assertEqual(incumbent(panel), 0)
        self.assertTrue(judge(panel, REFERENCES)["kept"])
        panel["rows"][0]["times_ms"][-1] = 0
        panel["rows"][0]["status"] = "failed"
        self.assertEqual(incumbent(panel), 0)
        self.assertTrue(judge(panel, REFERENCES)["kept"])
        panel["rows"][0]["time_ms"] = "CompilationFailedConfig"
        self.assertEqual(incumbent(panel), 1)
        self.assertTrue(judge(panel, REFERENCES)["speed"] > 1)
        panel["rows"][-1]["times_ms"] = [1.0] * 7
        self.assertFalse(prefix_ok(panel["rows"][-1]))
        self.assertTrue(judge(panel, REFERENCES)["kept"])

    def test_noscore_keeps_family(self):
        from atlas.analysis import summarize_predictions
        from atlas.archive import gain
        from atlas.replay import losses

        panel = {"rows": [{"time_ms": 1.0, "times_ms": [1.0] * 32} for i in range(144)]}
        panel["rows"][0]["times_ms"][-1] = 0.0
        self.assertEqual(incumbent(panel), 0)
        self.assertEqual(gain(panel, 25, "choose"), 1.0)
        forecast = [
            dict(source=0.12, probes=0.13, specs=0.14, observed=gain(panel, i, "score"))
            for i in range(16, 144)
        ]
        self.assertEqual(losses(forecast)["eligible"], 0)
        result = summarize_predictions({"gemm": {"predictions": forecast}})
        self.assertEqual(result["missing"], ["gemm"])
        self.assertIsNone(result["probes_minus_specs"]["delta"])
        self.assertTrue(judge(panel, 25)["kept"])
        for row in panel["rows"][:16]:
            row["times_ms"] = []
        self.assertIsNone(incumbent(panel))
        self.assertIsNone(gain(panel, 25, "choose"))
        self.assertTrue(judge(panel, 25)["kept"])

    def test_profile_incomplete_rows(self):
        directory = ROOT / "traces/panels"
        panels = [
            load_panel(f) for f in sorted(directory.glob("*.json.gz")) if "_W7800" not in f.name
        ]
        self.assertEqual(len(panels), 20)
        rows = [r for p in panels for r in p["rows"]]
        self.assertEqual(sum(len(r["times_ms"]) == 7 for r in rows), 15)
        self.assertEqual(
            sum(isinstance(r["time_ms"], str) and len(r["times_ms"]) == 32 for r in rows), 8
        )
        self.assertEqual(sum(prefix_ok(r) and not complete(r) for r in rows), 0)

    def test_meter_integrity(self):
        with self.assertRaises(ValueError):
            compare(dict(compiled=[2.0] * 31, generated=[1.0] * 31), require_vendor=True)
        run = dict(
            policy="minimal",
            families=[
                dict(
                    op=op,
                    requests=[],
                    reports=[
                        dict(checkpoint=16, task=t.id) for t in load_tasks("test") if t.op == op
                    ],
                )
                for op in OPS
            ],
        )
        with self.assertRaisesRegex(ValueError, "meter"):
            point(run, 16)
        with self.assertRaises(ValueError):
            parse_meter("total: 80")
        log = (
            "common_perf_print:     samplers time =  0.01 ms / 48 tokens\n"
            "common_perf_print:  prompt eval time = 14.98 ms / 46 tokens"
        )
        self.assertEqual(
            parse_meter(log), dict(total=48, output_including_eos=2, input=46, reasoning=0)
        )

    def test_psd_mixed_families(self):
        prior = Prior({}, DEVICES["W6600"])
        examples = [
            Arm(
                family,
                family,
                "compute",
                str(i),
                20.0,
                0.0,
                0.0,
                8.0,
                3.0,
                0.0,
                tuple(float(i == j) * 3 for j in range(5)),
            )
            for family in ["gemm", "convolution"]
            for i in range(5)
        ]
        post = Posterior(prior, [Label(a, 0.17) for a in examples])
        for a in examples:
            self.assertTrue(all(math.isfinite(x) for x in post.predict(a)))
        self.assertGreater(post.predict(replace(examples[0], family="other"))[1], 0)

    def test_online_equals_batch(self):
        from atlas.replay import OnlineGP

        universe = arms(Task("gemm", 71, 139, 23))
        gp = OnlineGP(universe)
        prior = Prior({}, DEVICES["W6600"], "scratch")
        labels = []
        for i in range(10):
            lab = Label(universe.pop((i * 3 + 2) % len(universe)), math.cos(i) * 1.2)
            labels.append(lab)
            gp.add(lab, universe)
            model = Posterior(prior, labels)
            for arm in universe:
                mean, sd = model.predict(arm)
                self.assertAlmostEqual(gp.score(arm), mean + 1.75 * sd, places=9)

    def test_neutral_prompt(self):
        for mode in ["evolution", "portfolio"]:
            text = request("W6600", "axpby", mode, [("b64w1p", 0.8)], list(SCHEDULES)[1:])["prompt"]
            self.assertNotIn("predicted order", text)
            self.assertIn("Remaining schedules", text)

    def test_fail_closed_without_hardware(self):
        def old(x, y):
            return 0.625 * x + 0.375 * y

        with patch("atlas.cuda.shutil.which", return_value=None):
            result = optimize(Task("axpby", 1, 1), old)
        self.assertIs(result.implementation, old)
        self.assertEqual(result.status, "keep")
        self.assertEqual(result.implementation(2.0, 3.0), 2.375)

    def test_inference_cache_fail_closed(self):
        from atlas.core import digest

        q = request("W6600", "gemm", "minimal")
        obj = dict(
            key=digest(q), query=q, status="ok", returncode=0, answer="A", meter_log="", usage={}
        )
        with self.assertRaises(ValueError):
            validate(q, obj)
        self.assertNotIn("H100", q["prompt"])
