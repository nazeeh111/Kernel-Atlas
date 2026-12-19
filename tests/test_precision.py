"""Check shared calibration perturbations rather than independent setting errors."""

from __future__ import annotations

import math
import unittest
from importlib.util import find_spec

from atlas.core import ROOT, read


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class ProbePrecision(unittest.TestCase):
    def test_box_is_per_profile(self):
        import numpy as np

        from scripts.precision import Sensitivity

        linear = np.zeros((1, 6, 2))
        linear[0, 0, 0] = 1
        linear[0, 0, 1] = -1
        s = Sensitivity([[1, 1]], linear, [0.5, 0.5])
        # Opposite slopes cancel for every shared perturbation up to log radius 1.
        self.assertAlmostEqual(s.mean_max(math.exp(0.5)), 1)
        self.assertAlmostEqual(s.mean_max(math.exp(1.5)), 1.5)
        with self.assertRaises(ValueError):
            s.evaluate(0.9)
        with self.assertRaises(ValueError):
            Sensitivity([[1, 1]], linear, [0.5, 0.4])

    def test_breakpoint_and_common_offsets(self):
        import numpy as np

        from scripts.precision import R, Sensitivity

        expected = math.log(1.05)
        q = R.T @ np.ones((4, 1))
        self.assertTrue(np.allclose(np.array([1] * 3 + [10] * 3) @ q, 0))
        area = Sensitivity([[0]], q[None, :, :] / np.abs(q).sum(), [1])
        bracket = area.bracket(expected)
        self.assertLess(bracket["safe_ppm"], 50000)
        self.assertGreater(bracket["adverse_ppm"], 50000)
        self.assertLess(bracket["safe_loss"], expected)
        self.assertGreater(bracket["adverse_loss"], expected)

    def test_published_diagnostics(self):
        from scripts.precision import TOL

        out = read(ROOT / "results/precision/calibration.json")["results"]
        for k, d in out.items():
            key = min(d["methods"], key=d["methods"].get)
            self.assertEqual(key, d["strictest"])
            first = d["worst_unrounded_mae"]["1.0"]
            if k in ["familiar", "withheld"]:
                ref = read(ROOT / "results/portability/summary.json")["prediction"][k][
                    "estimates"
                ]["probes"]["error"]
            else:
                ref = read(ROOT / "results/unseen/summary.json")["prediction"][
                    "families"
                ][k]["methods"]["probes"]["mae"]
            self.assertLess(abs(ref - first), TOL)
            if k == "related":
                self.assertGreater(first, d["methods"][key])
                self.assertEqual(d["bracket"]["status"], "no strict initial advantage")
            else:
                self.assertLess(d["bracket"]["safe_loss"] + TOL, d["methods"][key])
                self.assertGreater(
                    d["bracket"]["adverse_loss"] - TOL, d["methods"][key]
                )
