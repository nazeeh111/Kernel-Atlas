"""Exercise the public readers, evaluator and analysis on checked-in data."""

import copy
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from atlas.archive import load_panel
from atlas.checks import equivalent, validate_accounting
from atlas.core import OPS, ROOT, read
from atlas.experiment import SOURCE
from atlas.simulator import DESIGN, Scenario
from scripts import audit_inputs, controls, import_panel, transfer


class Reader(unittest.TestCase):
    def test_multiline_and_failed_records(self):
        panel = load_panel(ROOT / "traces/panels/convolution_W7800.json.gz")
        self.assertEqual(sum(r["status"] == "failed" for r in panel["rows"]), 7)
        whole = dict(
            device_name=panel["reported_name"],
            tune_params_keys=panel["params"],
            problem_size=panel["shape"],
            cache={},
        )
        for key, reduced in zip(panel["keys"], panel["rows"], strict=True):
            payload = dict(zip(panel["params"], map(int, key.split(",")), strict=True))
            payload.update(
                time=reduced["time_ms"], times=reduced["times_ms"], **reduced["components_ms"]
            )
            whole["cache"][key] = payload
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "archive.gz"
            p.write_bytes(gzip.compress(json.dumps(whole, indent=2).encode()))
            with self.assertRaisesRegex(ValueError, "object mismatch"):
                import_panel.parse(p, "W7800", "convolution", panel)
            with patch.object(import_panel, "check_blob"):
                self.assertEqual(panel, import_panel.parse(p, "W7800", "convolution", panel))
        counts = audit_inputs.check(whole, panel, panel["keys"])
        self.assertEqual(counts["ok"], 137)
        key = next(k for k, v in whole["cache"].items() if v["times"])
        original = copy.deepcopy(panel)
        whole["cache"][key]["times"][6] *= 2
        with self.assertRaisesRegex(ValueError, "record"):
            audit_inputs.check(whole, original, original["keys"])

    def test_duplicate_json_key(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"k": 0, "k": 1}', object_pairs_hook=import_panel.unique)

    def test_input_commitments(self):
        replay = ROOT / "traces/replay"
        for name in ("import-check", "target-input-check"):
            from atlas.core import digest

            record = read(replay / (name + ".json"))
            self.assertTrue(record["same_as_bundle"])
            self.assertEqual(record["protocol"], read(ROOT / "protocols/freeze.json")["root"])
            for path, h in record["panels"].items():
                self.assertEqual(h, digest(load_panel(ROOT / "traces/panels" / path)))


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = read(ROOT / "traces/clean/raw.json")

    def test_recompute(self):
        result = transfer.summarize(self.raw, ptx_path=ROOT / "traces/clean/transfer.ptx")
        equivalent(read(ROOT / "traces/clean/payback.json"), result)
        self.assertTrue(result["clean_checkout"])
        self.assertEqual(result["gpu_action"], "keep")
        self.assertIsNone(result["host_payback"]["calls"])

    def test_tamper(self):
        for key in ("dispatch", "cells", "fp32", "guards", "candidate_sha256"):
            record = copy.deepcopy(self.raw)
            record["device_ir"]["cases"][-1][key] = None
            with self.assertRaises(ValueError):
                transfer.summarize(record)
        for key in ("unit", "sdk_shim", "engine"):
            record = copy.deepcopy(self.raw)
            record["device_ir"]["build"][key] = "altered"
            with self.assertRaises(ValueError):
                transfer.summarize(record)


class Controls(unittest.TestCase):
    def test_same_evaluator_on_frozen_actions(self):
        src = load_panel(SOURCE)
        scenario = Scenario("W6600", DESIGN["seed"], src["calibration"])
        run = load_panel(ROOT / "traces/development/autotune.json.gz")
        for op, block in zip(OPS, run["families"], strict=True):
            orders = {t["task"]: [e["code"] for e in t["history"]] for t in block["tasks"]}
            order = dict(orders=orders, requests=[], decisions=orders)
            generated = controls.score(scenario, controls.tasks_for(op), "kt_mls", order)
            validate_accounting(dict(families=[generated], probes=[]))
            for source in block["reports"]:
                row = next(
                    r
                    for r in generated["reports"]
                    if (r["task"], r["checkpoint"]) == (source["task"], source["checkpoint"])
                )
                equivalent(row, source)
            for a, b in zip(generated["tasks"], block["tasks"], strict=True):
                equivalent(a["confirmations"], b["confirmations"])
            bad = copy.deepcopy(order)
            next(iter(bad["orders"].values())).pop()
            with self.assertRaises(ValueError):
                controls.validate_order(bad, controls.tasks_for(op), "kt_mls")
