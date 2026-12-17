"""Bind the downloadable kernels and recorded costs to their underlying trials."""

import copy
import gzip
import math
import unittest

from atlas.archive import load_panel
from atlas.checks import equivalent
from atlas.core import ROOT, SCHEDULES, emit, file_hash, read
from scripts.archive_payback import audit, summaries
from scripts.export import plan
from scripts.targets import ARCHES, BLACKWELL, EXPORTED, evaluate, inspect


class ExportEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episode = load_panel(ROOT / "traces/test/atlas.json.gz")
        cls.score = read(ROOT / "results/test/scenario.json")["primary"]
        cls.proof = load_panel(ROOT / "traces/rebuilds/checkpoint-8.json.gz")
        cls.manifest = read(EXPORTED / "manifest.json")

    def test_materialized_transfer(self):
        files, rows = plan(self.episode, self.score, self.proof, 8)
        self.assertEqual(self.manifest["hardware_action"], "keep")
        self.assertIs(self.manifest["activation_authority"], False)
        self.assertEqual(self.manifest["choices"], rows)
        self.assertEqual(self.manifest["programs"], 5)
        self.assertEqual(self.manifest["suite_tasks"], 24)
        self.assertEqual(self.manifest["simulated_admissions"], 7)
        self.assertEqual(set(files), {p.name for p in EXPORTED.glob("*.cu")})
        self.assertEqual(
            self.manifest["ptx_sha256"], file_hash(ROOT / "traces/rebuilds/checkpoint-8.ptx")
        )
        self.assertEqual(sum(item["source"] is not None for item in rows), 7)
        for row in rows:
            self.assertEqual(row["gpu_action"], "keep")
            if row["source"] is None:
                self.assertEqual(row["simulated_selection"], "incumbent")
                self.assertNotIn("sha256", row)
                self.assertEqual(row["simulated_speed"], 1.0)
                continue
            path = EXPORTED / row["source"]
            task = row["task"]
            code = row["simulated_selection"]
            self.assertEqual(path.read_text(), emit(task["op"], code))
            self.assertEqual(file_hash(path), row["sha256"])
            self.assertEqual(row["block_x"], SCHEDULES[code].block)
            self.assertEqual(
                row["grid_x"],
                math.ceil(task["rows"] * task["cols"] / (row["block_x"] * SCHEDULES[code].width)),
            )

    def test_reject_other_checkpoint_and_modified_program(self):
        modified = copy.deepcopy(self.proof)
        for row in modified["proof"]["cases"]:
            row["candidate_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "evidence disagree"):
            plan(self.episode, self.score, modified, 8)
        with self.assertRaisesRegex(ValueError, "unexpected release point"):
            plan(self.episode, self.score, self.proof, 4)

    def test_assembly_identity_and_execution(self):
        folder = ROOT / "traces/targets"
        result = evaluate(folder, ROOT / "scratch/check-example", full=False)
        equivalent(result, read(ROOT / "results/diagnostics/target-compilation.json"))
        self.assertEqual({row["target"] for row in result["modules"]}, set(ARCHES))
        self.assertEqual(result["tests"], 1048)
        self.assertEqual(result["gpu_action"], "keep")
        more = evaluate(folder, ROOT / "scratch/check-example", full=False, arches=BLACKWELL)
        equivalent(more, read(ROOT / "results/diagnostics/blackwell-compilation.json"))
        self.assertEqual({row["target"] for row in more["modules"]}, set(BLACKWELL))
        self.assertEqual(more["tests"], 1048)
        stem = "bias_relu_b256w4s"
        for arch in (*ARCHES, *BLACKWELL):
            data = load_panel(folder / arch / (stem + ".json.gz"))
            ptx = gzip.decompress((folder / arch / (stem + ".ptx.gz")).read_bytes()).decode()
            labels = {"atlas_generated": ("bias_relu", "b256w4s")}
            equivalent(inspect(ptx, arch, labels, data["seed"]), data["checks"])
            with self.assertRaisesRegex(ValueError, "incorrect architecture"):
                inspect(ptx.replace(".target " + arch, ".target sm_80"), arch, labels, data["seed"])
            with self.assertRaisesRegex(ValueError, "entry points"):
                inspect(ptx, arch, {}, data["seed"])


class ArchivedCosts(unittest.TestCase):
    def test_payback(self):
        records = audit()
        summary = read(ROOT / "results/diagnostics/archive-payback.json")
        self.assertEqual(len(records), 1224)
        self.assertEqual(len(summary["groups"]), 108)
        self.assertFalse(summary["generated_coverage"])
        self.assertFalse(summary["allocation_meter"])
        equivalent(summaries(records), summary["groups"])
        for row in records:
            delta = row["incumbent_us"] - row["selected_us"]
            for key, extra in (
                ("lookup_only_calls", 0),
                ("including_banks_calls", row["required_banks_s"]),
            ):
                if row["kept"] or delta <= 0:
                    self.assertIsNone(row[key])
                else:
                    cost = 1e6 * (row["proxy_lookup_s"] + extra)
                    self.assertLess((row[key] - 1) * delta, cost)
                    self.assertGreaterEqual(row[key] * delta, cost)
        conv = {r["policy"]: r for r in records if r["family"] == "convolution" and r["cap"] == 16}
        self.assertIsNone(conv["atlas"]["lookup_only_calls"])
        self.assertEqual(conv["atlas_full"]["selected_index"], 51)
        self.assertEqual(conv["atlas_full"]["lookup_only_calls"], 153028)
        self.assertEqual(conv["atlas_full"]["including_banks_calls"], 418287)
