"""Consistency of the released CUDA index, application costs and four-axis reports."""

import copy
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.core import ROOT, file_hash, read
from scripts.catalog import build
from scripts.frontiers import evaluate, summarize
from scripts.host_intervals import draw, estimate


class Release(unittest.TestCase):
    def test_index(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            summary = build(folder, ("test",))
            self.assertEqual(summary["admissions"], 7)
            self.assertEqual(summary["choices"], 24)
            self.assertEqual(summary["programs"], 5)
            for f, digest in summary["files"].items():
                self.assertEqual(file_hash(ROOT / "examples/selected" / f), digest)
            with (folder / "decisions.csv").open() as stream:
                for r in csv.DictReader(stream):
                    self.assertEqual(r["gpu_action"], "keep")
                    if r["admitted"] == "True":
                        self.assertTrue(r["verification_digest"])
                        self.assertGreaterEqual(float(r["min_confirmation_bound"]), 1.03)
                    else:
                        self.assertFalse(r["source"])
                        self.assertEqual(float(r["speed"]), 1.0)

    def test_all_costs(self):
        html = (ROOT / "docs/explorer.html").read_text()
        first = json.loads(html.split('id="record">', 1)[1].split("</script>", 1)[0])["studies"][0]
        points, pairs, g = evaluate(first)
        self.assertEqual(len(points), 225)
        self.assertEqual(g["calls_available"], 347142299)
        self.assertEqual(g["calls_1"], 2774865786)
        values = {(r["archive"], r["reference"], r["reference_cap"]): r for r in pairs}
        self.assertEqual(values["available", "evolution", 16]["pass"], True)
        self.assertEqual(values["1", "evolution", 16]["pass"], False)
        self.assertEqual(values["13", "evolution", 16]["pass"], True)
        self.assertTrue(values["available", "minimal", 16]["fastest_agent"])
        self.assertFalse(values["available", "minimal", 16]["pass"])
        self.assertIsNone(values["available", "kt_mls", 16]["token_ratio"])
        self.assertEqual(summarize(points, pairs, [g])[0]["fastest_agent_passes"], 0)
        invalid = copy.deepcopy(first)
        invalid["app"]["steps"][2]["selected"] = "incumbent"
        with self.assertRaises(ValueError):
            evaluate(invalid)

    def test_stratified_rounds(self):
        import random

        builds = read(ROOT / "traces/application/raw.json")["builds"]
        rounds = [dict(r) for r in builds[1]["data"]["rounds"]]
        resampled = draw(rounds, 5, random.Random(11))
        self.assertEqual(len(rounds), len(resampled))
        self.assertTrue(all(r in rounds for r in resampled))
        with self.assertRaises(ValueError):
            draw(rounds, 0, random.Random(1))
        all_rows = [dict(r) for b in builds[1:] for r in b["data"]["rounds"]]
        check = estimate(all_rows)
        self.assertLess(check["saving_us"], 0)
        self.assertEqual(check["incumbent"], "accelerate")


class IndependentReader(unittest.TestCase):
    def test_unrounded_score_and_unpriced_gate(self):
        from scripts.recount import gate
        from scripts.recount import read as raw_read

        run = raw_read(ROOT / "traces/test/evolution.json.gz")
        event = next(
            e
            for f in run["families"]
            for task in f["tasks"]
            for e in task["confirmations"]
            if e["accepted"]
        )
        expected = gate(event, run["device"], run["seed"])
        self.assertTrue(expected[0])
        self.assertEqual(event["speed"], expected[1])
        for modified in [
            dict(event, speed=event["speed"] + 1e-11),
            dict(event, gpu_seconds=0.0),
            dict(event, accepted=False),
            dict(event, checks=event["checks"][:1]),
        ]:
            with self.assertRaises(ValueError):
                gate(modified, run["device"], run["seed"])

    def test_reprice_registered_pair(self):
        from scripts.recount import raw_points

        key = read(ROOT / "protocols/design.json")["target_seed"]
        a = raw_points("H100", key, "atlas")[8]
        b = raw_points("H100", key, "evolution")[16]
        self.assertEqual((a["admissions"], b["admissions"]), (7, 7))
        self.assertTrue(a["speed"] >= b["speed"])
        self.assertLessEqual(2 * a["gpu_seconds"], b["gpu_seconds"])
        self.assertLessEqual(2 * a["tokens"], b["tokens"])
        self.assertGreater(2 * (a["gpu_seconds"] + a["setup"]), b["gpu_seconds"])
