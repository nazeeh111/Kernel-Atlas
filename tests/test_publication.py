"""Post-study checks that exercise the actual release records."""

import copy
import gzip
import unittest
from unittest.mock import patch

from atlas.archive import load_panel
from atlas.checks import equivalent
from atlas.core import ROOT, Task, read
from atlas.cuda import optimize
from scripts.billing import applications
from scripts.boundaries import bodies, check
from scripts.recovery import bounds


class BoundaryEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT / "traces/boundaries"
        cls.data = load_panel(cls.folder / "cases.json.gz")
        cls.assembly = cls.folder / "boundary.ptx.gz"

    def test_lane_programs(self):
        summary = check(self.data, self.assembly)
        equivalent(summary, read(self.folder / "summary.json"))
        self.assertEqual(summary["matching_instruction_bodies"], 126)
        self.assertEqual(summary["cases"], 378)
        self.assertEqual(summary["cells"], 816102)
        self.assertGreater(summary["subnormal"], 0)

    def test_change_detection(self):
        altered = copy.deepcopy(self.data)
        altered["cases"][-1]["dispatch"] += 1
        with self.assertRaises(ValueError):
            check(altered, self.assembly)
        with self.assertRaisesRegex(ValueError, "unbound PTX"):
            check(self.data, ROOT / "traces/ptx/catalog.ptx.gz")

    def test_order_normalization_preserves_ops(self):
        ptx = gzip.decompress(self.assembly.read_bytes()).decode()
        self.assertIn("ld.global", ptx)
        self.assertNotEqual(bodies(ptx), bodies(ptx.replace("ld.global", "st.global", 1)))


class Reporting(unittest.TestCase):
    def test_fallback_identity(self):
        def incumbent(x, y):
            return max(x + y, 0.0)

        with patch("atlas.cuda.shutil.which", return_value=None):
            result = optimize(Task("bias_relu", 1, 1), incumbent)
        self.assertIs(result.implementation, incumbent)
        self.assertEqual(result.implementation(-1.2, 1.5), incumbent(-1.2, 1.5))
        self.assertEqual(result.status, "keep")
        self.assertEqual(result.trace["reason"], "missing compute-sanitizer")
        self.assertIsNone(result.source)

    def test_sensitivity_table(self):
        values = applications()
        self.assertEqual(len(values), 40)
        for row in values:
            if row["fusion_fraction"] >= 0.03:
                self.assertIsNone(row["calls"])
            else:
                self.assertGreater(row["calls"], 0)

    def test_recovery_reserve(self):
        bill = bounds()
        self.assertEqual({v["policy"] for v in bill["affected"]}, {"evolution"})
        self.assertEqual({v["study"] for v in bill["affected"]}, {"adaptive", "ada"})
        self.assertEqual(
            sum(v["with_reserve"] - v["logical_tokens"] for v in bill["affected"]), 282
        )
