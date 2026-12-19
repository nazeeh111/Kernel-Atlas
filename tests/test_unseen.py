"""Only anchor timings and synthetic edge cases are needed by the pre-opening tests."""

from __future__ import annotations

import copy
import unittest
from importlib.util import find_spec

from atlas.core import read
from portability.archive import CAL, PANEL
from unseen.panel import KERNELS


class Metadata(unittest.TestCase):
    def test_sections_distinct(self):
        from atlas.core import ROOT

        panel = read(ROOT / "unseen/panel.json")
        self.assertEqual(len(panel["devices"]), 63)
        self.assertEqual(
            set(KERNELS), {k for k, n in panel["available"].items() if n >= 52}
        )
        old = read(PANEL)
        prior = {j for d in old["devices"] for j in d["sections"].values()}
        current = [j for d in panel["devices"] for j in d["sections"].values()]
        self.assertFalse(prior & set(current))
        self.assertEqual(len(current), len(set(current)))
        self.assertEqual(
            [len(panel["catalogs"][k]["keys"]) for k in KERNELS], [4, 4, 6, 12, 44]
        )


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class OutOfFamily(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from unseen.study import assemble, propose

        cls.model, cls.panel, cls.views = assemble()
        cls.fixed = propose()

    def test_prior_calibration_digest(self):
        from portability.archive import get
        from unseen.study import CALIBRATION, check_calibration

        view = get(CALIBRATION)
        check_calibration(read(PANEL), view, self.model.plans)
        # Check even a valid-looking change on an excluded device.
        key = self.panel["omitted"][0]
        view["rows"][key]["xaxpy"][self.model.plans["probes"]["xaxpy"][0]] *= 1.001
        with self.assertRaisesRegex(ValueError, "historical calibration changed"):
            check_calibration(read(PANEL), view, self.model.plans)

    def test_refuses_leakage(self):
        d = self.panel["devices"][0]
        obs = {
            f: {j: self.views[d["id"]][f][j] for j in self.model.plans["probes"][f]}
            for f in CAL
        }
        with self.assertRaises(ValueError):
            self.model.update(d, "hardware", obs)
        with self.assertRaises(ValueError):
            self.model.update(d, "probes", obs | {"Xdot": {0: 1}})
        obs["xaxpy"][0] = 100.0
        with self.assertRaises(ValueError):
            self.model.update(d, "probes", obs)

    def test_heldout_device_does_not_affect_others(self):
        from unseen.forecast import forecast

        devices = self.panel["devices"]
        i = devices[0]["id"]
        views = copy.deepcopy(self.views)
        views[i]["copy"][self.model.plans["probes"]["copy"][1]] *= 2
        base = self.fixed["predictions"]
        alt = forecast(self.model, devices, views)
        self.assertNotEqual(alt[i]["probes"], base[i]["probes"])
        for k, rows in alt.items():
            self.assertEqual(rows["hardware"], base[k]["hardware"])
            if k != i:
                self.assertEqual(rows["probes"], base[k]["probes"])

    def test_prices_and_shared_features(self):
        from unseen.forecast import SEARCH, plan

        for i, row in self.fixed["portfolios"].items():
            for method in SEARCH:
                trials = plan(row, method)
                self.assertEqual(
                    sum(map(len, trials.values())),
                    5 if method in ("fixed", "probes") else 11,
                )
                for f, ids in trials.items():
                    self.assertNotIn(row["reference"][f], ids)
                    self.assertEqual(len(ids), len(set(ids)))
            # Both dot stages use the same WGS proxy and must agree after reindexing.
            for pred in self.fixed["predictions"][i].values():

                def mapped(name, table=pred):
                    return dict(
                        zip(
                            self.panel["catalogs"][name]["keys"],
                            table[name],
                            strict=True,
                        )
                    )

                self.assertEqual(mapped("Xdot"), mapped("XdotEpilogue"))

    def test_negative_gate_and_failed_lookup(self):
        from unseen.score import forecast_summary, portfolio, predictions

        devices = self.panel["devices"]
        truth = {
            d["id"]: {
                f: [1.0] * len(c["keys"]) for f, c in self.panel["catalogs"].items()
            }
            for d in devices
        }
        i = devices[0]["id"]
        ref = self.fixed["portfolios"][i]["reference"]["Xdot"]
        truth[i]["Xdot"][ref] = 0
        errors = predictions(self.panel, self.fixed, truth)
        out = forecast_summary(devices, errors)
        self.assertFalse(out["overall_pass"])
        self.assertEqual(out["missing"], [i])
        rows = portfolio(self.panel, self.fixed, truth)
        self.assertEqual(len(rows), 63 * 5 * 8)
        self.assertEqual(sum(r["failed"] for r in rows), 8)
        self.assertTrue(all(not r["admitted"] and r["speed"] == 1 for r in rows))
