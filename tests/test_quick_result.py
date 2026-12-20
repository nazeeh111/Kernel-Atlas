"""Verify the lightweight calculator against released scores and failure cases."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_result as q


class Calculator(unittest.TestCase):
    def test_weighting_and_sharing_change_the_answer(self):
        warm = q.result()
        self.assertTrue(warm["joint"])
        self.assertEqual(
            (warm["fixed_agent"], warm["passes"], warm["draws"]), ("portfolio", 16, 23)
        )
        self.assertEqual(
            (warm["candidate"]["admissions"], warm["reference"]["admissions"]), (156, 153)
        )
        self.assertEqual((warm["emitted_programs"], warm["verified_task_records"]), (29, 9384))
        self.assertEqual(warm["restart_replays_and_reserves"], 2525)
        cold = q.result(uses=1)
        self.assertEqual(cold["passes"], 0)
        self.assertFalse(cold["aggregate"]["half_time"])
        self.assertFalse(q.result(uses=32)["joint"])
        self.assertTrue(q.result(uses=33)["joint"])
        profile = q.result(equal_profiles=True)
        self.assertFalse(profile["joint"])
        self.assertFalse(profile["aggregate"]["speed"])
        self.assertEqual(profile["passes"], 16)

    def test_require_every_worker_and_charge_failed_compiles(self):
        base = q.ROOT / "results/crossed-costs"
        key = ("H100", 1113056202, "portfolio")
        stage = next(
            r for r in q.rows(base / "stages.csv") if q.key(r) == key and r["checkpoint"] == "16"
        )
        workers = [
            r for r in q.rows(base / "workers.csv") if q.key(r) == key and r["checkpoint"] == "16"
        ]
        self.assertEqual(q.charges(stage, workers)[1], 2640)
        with self.assertRaisesRegex(ValueError, "worker identities"):
            q.charges(stage, workers[:-1])
        with self.assertRaisesRegex(ValueError, "worker identities"):
            q.charges(stage, workers[:-1] + [workers[0]])
        with self.assertRaisesRegex(ValueError, "missing or extra work"):
            q.charges(dict(stage, failed_build_s_included="0"), workers)
        with self.assertRaisesRegex(ValueError, "model accounting"):
            q.charges(dict(stage, reasoning_in_sampled="100"), workers)

    def test_omit_or_alter_a_fallback(self):
        original = q.json.load

        def modified(stream):
            obj = original(stream)
            item = next(r for r in obj if not r["accepted"])
            item["speed"] = 1.8
            return obj

        with patch.object(q.json, "load", modified):
            with self.assertRaisesRegex(ValueError, "invalid fallback"):
                q.result()

    def test_changed_source_bytes_cannot_pass(self):
        src = q.ROOT / "examples/crossed"
        manifest = q.read(src / "manifest.json")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "examples/crossed"
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_bytes((src / "manifest.json").read_bytes())
            for name in manifest["files"]:
                (folder / name).write_bytes((src / name).read_bytes())
            name = next(a for a in manifest["files"] if a.endswith(".cu"))
            with (folder / name).open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "different CUDA source"):
                q.programs(Path(tmp), {})
