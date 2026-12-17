"""Use a genuine saved observation, then change individual fields to test guards."""

import copy
import tempfile
import unittest
from pathlib import Path

from atlas.core import ROOT, file_hash, read
from scripts.batch import demo, output, step


class BatchPlanner(unittest.TestCase):
    def setUp(self):
        self.document = read(ROOT / "examples/batch-one.json")

    def test_live_interface_with_saved_prefix(self):
        expected = step(self.document)
        self.assertEqual(expected["gpu_action"], "keep")
        self.assertEqual(expected["paid"], 1)
        self.assertEqual(expected["next"]["task"]["op"], "transpose")
        self.assertEqual(expected["next"]["action"], "probe")
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            output(folder, expected)
            path = folder / expected["next"]["filename"]
            self.assertEqual(file_hash(path), expected["next"]["sha256"])
            self.assertEqual(read(folder / "decision.json"), expected)
            path.write_text("modified")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                output(folder, expected)

    def test_rebind_and_billing(self):
        edited = copy.deepcopy(self.document)
        edited["device"]["bandwidth"] *= 2
        with self.assertRaisesRegex(ValueError, "identity"):
            step(edited)
        self.document["history"][0]["duration_s"] = 1e-10
        with self.assertRaisesRegex(ValueError, "omits timing"):
            step(self.document)

    def test_charged_failure(self):
        r = self.document["history"][0]
        r.pop("timing_us")
        r["failed"] = True
        d = step(self.document)
        self.assertEqual(d["failures"], 1)
        self.assertEqual(d["known_s"], self.document["setup_s"] + r["duration_s"])
        self.assertEqual(d["gpu_action"], "keep")

    def test_caller_archive_and_cold(self):
        self.document["history"] = []
        self.document["tasks"] = self.document["tasks"][:2]
        self.document["sources"] = []
        self.assertEqual(step(self.document)["source"], "empty archive")
        target = self.document["device"]
        self.document["sources"] = [
            dict(
                device=target,
                observations=[dict(task=self.document["tasks"][0], code="b64w1p", ratio=1.4)],
            )
        ]
        with self.assertRaisesRegex(ValueError, "target in source"):
            step(self.document)
        self.document["sources"][0]["device"] = dict(target, name="prior")
        self.assertEqual(step(self.document)["source"], "caller measurements")

    def test_entire_development_round_trip(self):
        data, result = demo()
        self.assertEqual(result["phase"], "discovery complete")
        self.assertEqual(result["gpu_action"], "keep")
        self.assertEqual((result["paid"], result["failures"]), (93, 9))
        self.assertEqual([r["checkpoint"] for r in result["trace"]["checkpoints"]], [4, 8, 16])
        self.assertIsNone(result["next"])
        self.assertEqual(data["history"][:1], self.document["history"])
