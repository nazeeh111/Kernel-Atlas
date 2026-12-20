"""Host execution is separate from physical acceptance."""

import math
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

from atlas.core import Task, emit
from crossed import arrays


class Replay(unittest.TestCase):
    def test_lengths_and_fp32_contract(self):
        for op, shape in (
            ("gemm", (33, 55)),
            ("distance", (33, 55)),
            ("transpose", (15, 0)),
            ("axpby", (15, 15)),
            ("bias_relu", (15, 5)),
            ("silu_gate", (15, 15)),
        ):
            task = Task(op, 3, 5, 11 if op in ("gemm", "distance") else 1, 2)
            self.assertEqual(arrays.lengths(task), shape)
        self.assertEqual(arrays.packed([1, 2, 3], 3), array("f", [1.0, 2.0, 3.0]).tobytes())
        for values in ([1, 2], [1, 2, 3, 4], [math.nan, 1.0, 2.0], [math.inf, 1.0, 2.0]):
            with self.assertRaises(ValueError):
                arrays.packed(values, 3)

    def test_reject_drift_before_compiler(self):
        task = Task("silu_gate", 3, 5)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "candidate.cu"
            raw = emit(task.op, "b256w4s")
            path.write_text(raw)
            self.assertEqual(arrays.prepared(task, "b256w4s", path), raw.encode())
            for alternative in (raw + " ", emit(task.op, "b256w8s"), emit("axpby", "b256w4s")):
                path.write_text(alternative)
                with patch("subprocess.run") as runner:
                    with self.assertRaises(ValueError):
                        arrays.execute(task, "b256w4s", path, [], [])
                    runner.assert_not_called()

    def test_keep_never_invokes_native_code(self):
        no = dict(checkpoint=16, task=arrays.EXAMPLE, source=None)
        with (
            patch.object(arrays, "replay", return_value=({}, [no])),
            patch.object(arrays, "execute") as fn,
        ):
            out, decision = arrays.run(Path("unused"), arrays.EXAMPLE, [], [])
            self.assertIsNone(out)
            self.assertEqual(decision["gpu_action"], "keep")
            fn.assert_not_called()
