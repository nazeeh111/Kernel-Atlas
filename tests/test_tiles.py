"""Checks on the two post-study emitted programs and their interpreter."""

from __future__ import annotations

import copy
from dataclasses import replace
from unittest import TestCase

from atlas.core import ROOT, Task, read
from tiles.generate import Tile, emit
from tiles.ptx import OPS, bits, decode, real, run
from tiles.verify import host_report, loads, sources


class RegisterTile(TestCase):
    def test_source_and_tail(self):
        t, _ = sources()
        self.assertEqual(t, Tile(16, 32, 32, 8, 8))
        self.assertEqual(t.blocks(Task("gemm", 17, 33, 65)), 4)
        self.assertEqual(t.width, 8)
        with self.assertRaises(ValueError):
            replace(t, m=24)
        with self.assertRaises(ValueError):
            emit("axpby", t)
        with self.assertRaises(ValueError):
            t.blocks(Task("transpose", 1, 1))

    def test_integer_and_float_operations(self):
        self.assertEqual(OPS["shr.s32"](0x80000000, 31), 0xFFFFFFFF)
        self.assertEqual(OPS["shr.u32"](0x80000000, 31), 1)
        self.assertTrue(OPS["setp.lt.s64"](2**64 - 1, 0))
        self.assertFalse(OPS["setp.lt.u64"](2**64 - 1, 0))
        self.assertEqual(real(OPS["add.rn.f32"](bits(2.0**26), bits(1.0))), 2.0**26)
        self.assertEqual(real(OPS["mul.rn.f32"](bits(-1.5), bits(3.0))), -4.5)

    def test_interpret(self):
        t, _ = sources()
        folder = ROOT / "traces/tiles"
        raw = (folder / "gemm-tile.ptx").read_text()
        symbol = "atlas_register_tile"
        task = Task("gemm", 17, 33, 2, 3)
        result = run(decode(raw, symbol), task, t.block, t.blocks(task), 854, True)
        self.assertEqual(result["word_stores"], 561)
        self.assertEqual(result["word_loads"], loads(task, t))
        with self.assertRaisesRegex(ValueError, "incomplete grid"):
            run(decode(raw, symbol), task, t.block, 2, 854, True)
        with self.assertRaises(ValueError):
            decode(raw.replace("ld.global.b32", "atom.global.add.b32", 1), symbol)
        with self.assertRaises(ValueError):
            decode(raw, "other")
        # Redirect one input parameter to the output buffer.
        bad = raw.replace(symbol + "_param_0]", symbol + "_param_2]")
        self.assertNotEqual(bad, raw)
        with self.assertRaisesRegex(ValueError, "out-of-range load"):
            run(decode(bad, symbol), task, t.block, 4, 854, True)

    def test_traffic_ledger(self):
        t, _ = sources()
        cases = read(ROOT / "traces/tiles/checks.json")["cases"]
        self.assertEqual(len(cases), 14)
        self.assertEqual(sum(r["tile"]["word_loads"] for r in cases), 97852)
        self.assertEqual(sum(r["flat"]["word_loads"] for r in cases), 220264)
        self.assertEqual(loads(Task("gemm", 16, 32, 33), t), 12672)
        self.assertEqual(
            sum(
                r["tile"]["thread_instructions"] > r["flat"]["thread_instructions"]
                for r in cases
            ),
            4,
        )
        for r in cases:
            self.assertEqual(r["tile"]["word_stores"], r["flat"]["word_stores"])
            self.assertEqual(r["tile"]["task"], r["flat"]["task"])

    def test_cpu_verification(self):
        file = ROOT / "traces/tiles/host.json"
        proof = read(file)
        report = host_report(proof)
        self.assertEqual(report["audit_cases"], 36)
        self.assertEqual(report["hardware_action"], "keep")
        for key, bad in (
            ("unique_writes", False),
            ("inputs_intact", False),
            ("dispatch", 0),
            ("error_over_bound", 1.01),
        ):
            altered = copy.deepcopy(proof)
            altered["builds"][0]["cases"][0][key] = bad
            with self.assertRaises(ValueError):
                host_report(altered)
