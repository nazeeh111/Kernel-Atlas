"""Use only the source profiles for behavior tests, including poisoned inputs."""

from __future__ import annotations

import copy
import unittest
from importlib.util import find_spec

from atlas.core import read
from portability.archive import CAL, PANEL, SOURCE, TASKS, get, metadata, selection


class Split(unittest.TestCase):
    def test_registered_inputs(self):
        panel = read(PANEL)
        self.assertEqual(len(panel["devices"]), 117)
        self.assertEqual(sum(panel["groups"].values()) - panel["groups"]["source"], 65)
        self.assertEqual(sum(len(panel["catalogs"][f]["keys"]) for f in TASKS), 388)
        self.assertEqual(set(CAL) & set(TASKS), set())
        src = selection(panel, "source")
        self.assertEqual(get(SOURCE)["rows"].keys(), src.keys())
        self.assertFalse(set(src) & set(selection(panel, "test")))
        self.assertEqual(get(SOURCE)["observations"], 27664)

    def test_device_exclusion(self):
        for cc, name in (
            ("SM7.0", "V100"),
            ("SM7.2", "Xavier"),
            ("SM9.0", "GH200"),
            ("SM6.1", "Titan V"),
        ):
            entry = {
                "device_type": "GPU",
                "precision": "32",
                "device_vendor": "NVIDIA",
                "device": name,
                "kernel_family": "xgemm",
                "clblast_device_architecture": cc,
            }
            self.assertIsNone(metadata(entry))


@unittest.skipUnless(
    find_spec("numpy"), "install NumPy for the independent archive experiment"
)
class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from portability.predict import Predictor

        cls.panel = read(PANEL)
        cls.source = get(SOURCE)["rows"]
        cls.a = Predictor(cls.panel, cls.source, "familiar")
        cls.b = Predictor(cls.panel, cls.source, "withheld")
        # No target response, calibration or scoring, is read in this suite.
        cls.d = cls.b.targets[0]
        src = next(iter(cls.source.values()))
        cls.view = {
            f: [
                v if j in cls.a.plans["probes"][f] else None
                for j, v in enumerate(src[f])
            ]
            for f in CAL
        }

    def test_masks(self):
        for design in self.a.plans.values():
            self.assertEqual(set(design), set(CAL))
            self.assertTrue(
                all(len(set(idx)) == len(idx) == 3 for idx in design.values())
            )
        self.assertEqual(self.a.plans, self.b.plans)
        for method in ("source", "hardware"):
            with self.assertRaises(ValueError):
                self.b.predict(self.d, self.view, method)
        for extra in (
            {"xger": []},
            {"xaxpy": [None]},
            {"copy": [1.0] * len(self.view["copy"])},
        ):
            with self.assertRaises(ValueError):
                self.a.predict(self.d, dict(self.view, **extra), "probes")

    def test_architecture_exclusion_and_operator_firewall(self):
        from portability.predict import Predictor
        from portability.selection import family

        self.assertEqual(len({family(d) for d in self.a.sources}), 8)
        poison = copy.deepcopy(self.source)
        for r in poison.values():
            for f in TASKS:
                r[f] = [float("nan")]
        u = Predictor(self.panel, poison, "withheld")
        self.assertEqual(
            self.b.predict(self.d, self.view, "probes"),
            u.predict(self.d, self.view, "probes"),
        )
        poison[self.d["id"]] = {}
        with self.assertRaises(ValueError):
            Predictor(self.panel, poison, "withheld")

    def test_constant_rates_cancel(self):
        view = {
            f: [t * 16 if t is not None else None for t in arr]
            for f, arr in self.view.items()
        }
        for p in (self.a, self.b):
            actual = p.predict(self.d, view, "probes")
            self.assertEqual(actual, p.predict(self.d, self.view, "probes"))
            self.assertTrue(all(actual[f][p.base[f]] == 0 for f in TASKS))
        view["copy"][self.a.base["copy"]] = 0.0
        with self.assertRaises(ValueError):
            self.a.predict(self.d, view, "probes")

    def test_probe_budget_and_fallback(self):
        from portability.analysis import decide
        from portability.portfolio import CAPS, allowance, calibrations

        for cap in CAPS:
            for name in ("hardware", "probes", "fixed", "source", "scratch"):
                self.assertEqual(
                    6 * (1 + allowance(name, cap)) + calibrations(name), cap
                )
        self.assertEqual(allowance("probes", 24), 2)
        self.assertEqual(allowance("hardware", 24), 3)
        self.assertEqual(decide([1.0, 1.0, 0.0], 0, [1, 2]), (0, 1.0, False))
        self.assertEqual(decide([103.0, 100.0], 0, [1]), (1, 1.03, True))
        with self.assertRaises(ValueError):
            decide([1.0, 1.0], 0, [1, 1])

    def test_residual_sampling(self):
        from portability.stress import noise_pool

        pool, n, m = noise_pool()
        # 39 empty failures plus 8 failures with stale timing vectors.
        self.assertEqual((n, m), (39 + 8, 1152))
        self.assertEqual(len(pool), (m - n) * 32)

    def test_coverage_retains_failed_rows(self):
        from portability.analysis import forecast_rows
        from portability.predict import METHODS, MODES

        x = self.d["id"]
        actual = {x: {f: [1.0] * len(self.a.geom[f]) for f in TASKS}}
        pred = {
            m: {
                x: {a: {f: [0.0] * len(self.a.geom[f]) for f in TASKS} for a in METHODS}
            }
            for m in MODES
        }
        f = TASKS[0]
        j = next(j for j in range(1, len(self.a.geom[f])) if j != self.a.base[f])
        actual[x][f][j] = 0
        for mode in MODES:
            pred[mode][x]["probes"][f][j] = 1
        scores = list(forecast_rows(dict(self.panel, devices=[self.d]), pred, actual))
        self.assertEqual(sum(r["failed"] for r in scores), 2)
        self.assertEqual(len(scores), len(MODES) * len(METHODS) * len(TASKS))

    def test_one_unit_is_not_a_missing_clock(self):
        from portability.predict import weights

        targets = [d for d in self.a.targets if d["cu"] == 1]
        self.assertEqual(len(targets), 2)
        for d in targets:
            w = weights(self.a.sources, d)
            self.assertAlmostEqual(
                max(w), 0.1090872 if d["model"] == "Adreno 710" else 0.28129, places=5
            )
        tiny = [
            {"cu": 2, "mhz": 300, "vendor": "X"},
            {"cu": 8, "mhz": 500, "vendor": "X"},
        ]
        a = weights(tiny, {"cu": 1, "mhz": 1, "vendor": "Y"})
        self.assertGreater(a[0], a[1])

    def source_fixture(self):
        d = self.d
        i = d["id"]
        panel = dict(self.panel, devices=[*self.a.sources, d])
        sample = next(iter(self.source.values()))
        views = {
            i: {
                f: [
                    v if any(j in p[f] for p in self.a.plans.values()) else None
                    for j, v in enumerate(sample[f])
                ]
                for f in CAL
            }
        }
        return i, panel, views, {i: {f: list(sample[f]) for f in TASKS}}

    def test_failed_purchases_are_charged_separately(self):
        import csv
        import tempfile
        from pathlib import Path

        from portability.analysis import analyze
        from portability.portfolio import build
        from portability.predict import failed_calibrations, forecasts
        from portability.study import PREP

        key, panel, views, truth = self.source_fixture()
        choices = read(PREP)["selection"]
        for broken in ("fixed", "probes"):
            trial = copy.deepcopy(views)
            trial[key]["copy"][self.a.plans[broken]["copy"][1]] = 0.0
            failures = failed_calibrations(trial, self.a.plans)
            self.assertEqual(failures[key][broken], 1)
            other = "fixed" if broken == "probes" else "probes"
            self.assertEqual(failures[key][other], 0)
            forecast = forecasts(panel, self.source, trial)
            block = forecast["familiar"][key]
            self.assertEqual(block[broken], block["hardware"])
            self.assertEqual(
                block[other],
                forecasts(panel, self.source, views)["familiar"][key][other],
            )
            order = build(panel, self.source, forecast, choices)
            inputs = {"forecasts": forecast, "portfolios": order, "failures": failures}
            with tempfile.TemporaryDirectory() as tmp:
                summary = analyze(panel, inputs, truth, Path(tmp))
                self.assertEqual(summary["calibration_failures"][broken], 1)
                if broken == "probes":
                    self.assertFalse(summary["prediction"]["familiar"]["criterion"])
                with open(Path(tmp) / "points.csv") as stream:
                    points = {
                        r["policy"]: r
                        for r in csv.DictReader(stream)
                        if r["regime"] == "familiar" and r["cap"] == "24"
                    }
                self.assertEqual(int(points[broken]["failures"]), 1)
                self.assertEqual(int(points[broken]["lookups"]), 24)
                self.assertEqual(int(points[other]["failures"]), 0)
        test = copy.deepcopy(truth)
        task = next(
            f for f in TASKS if order["familiar"][key][f]["reference"] != self.a.base[f]
        )
        test[key][task][order["familiar"][key][task]["reference"]] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            s = analyze(panel, inputs, test, Path(tmp))
            self.assertFalse(s["prediction"]["familiar"]["criterion"])
            with open(Path(tmp) / "decisions.csv") as stream:
                impacted = [
                    r
                    for r in csv.DictReader(stream)
                    if r["regime"] == "familiar" and r["op"] == task
                ]
            self.assertTrue(impacted)
            self.assertTrue(
                all(
                    float(r["speed"]) == 1
                    and r["selected"] == r["reference"]
                    and int(r["failed"]) >= 1
                    for r in impacted
                )
            )
        test[key][task][self.a.base[task]] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            s = analyze(panel, inputs, test, Path(tmp))
            self.assertEqual(s["prediction"]["withheld"]["profiles_with_anchor"], 0)
            self.assertFalse(s["prediction"]["withheld"]["criterion"])

    def test_withheld_paths_ignore_every_scored_label(self):
        from unittest.mock import patch

        from portability import portfolio, predict, selection

        _, panel, views, _ = self.source_fixture()
        poison = copy.deepcopy(self.source)
        for r in poison.values():
            for f in TASKS:
                r[f] = [float("nan")]

        def run(data):
            choices = selection.choose(panel, data)
            p = predict.forecasts(panel, data, views)
            return p, choices, portfolio.build(panel, data, p, choices)

        modes = ("withheld",)
        with (
            patch.object(selection, "MODES", modes),
            patch.object(portfolio, "MODES", modes),
            patch.object(predict, "MODES", modes),
        ):
            self.assertEqual(run(self.source), run(poison))
