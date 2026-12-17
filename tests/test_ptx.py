import gzip
import unittest
from hashlib import sha256

from atlas.archive import load_panel
from atlas.core import OPS, ROOT, SCHEDULES, Task, read
from atlas.ir import identifier, unit
from scripts.ptx import decode, entries, execute


class DeviceAssembly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = ROOT / "traces/ptx"
        cls.text = gzip.open(folder / "catalog.ptx.gz", "rt").read()
        cls.entries = dict(entries(cls.text))
        cls.record = load_panel(folder / "functional.json.gz")
        cls.summary = read(folder / "summary.json")
        cls.name = identifier("axpby", "b128w4s")

    def test_catalog(self):
        pairs = [(op, key) for op in OPS for key in SCHEDULES]
        self.assertEqual(set(self.entries), {identifier(*p) for p in pairs})
        self.assertEqual(sha256(unit(pairs).encode()).hexdigest(), self.summary["unit_sha256"])
        self.assertEqual(sha256(self.text.encode()).hexdigest(), self.record["sha256"])
        self.assertEqual(self.record["sha256"], self.summary["sha256"])
        for op, s in pairs:
            item = self.record["entries"][identifier(op, s)]
            self.assertEqual((item["op"], item["code"]), (op, s))
            self.assertEqual(len(item["cases"]), 4)
            self.assertTrue(all(0 <= r["max_error_fraction"] <= 1 for r in item["cases"]))

    def test_assembly_result(self):
        program = decode(self.name, self.entries[self.name])
        result = execute(program, Task("axpby", 3, 33, stride=2), SCHEDULES["b128w4s"], 70931)
        self.assertEqual(result, self.record["entries"][self.name]["cases"][0])

    def test_corrupt_stores(self):
        import re

        text = self.entries[self.name]
        corrupted = re.sub(
            r"st\.global\.b32\s+\[%rd[0-9]+\]", "st.global.b32 [%rd3+1]", text, count=1
        )
        self.assertNotEqual(text, corrupted)
        with self.assertRaisesRegex(ValueError, "unaligned|out-of-domain"):
            execute(
                decode(self.name, corrupted),
                Task("axpby", 3, 33, stride=2),
                SCHEDULES["b128w4s"],
                70931,
            )

    def test_reject_unknown(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            decode(self.name, "bar.sync 0;")
