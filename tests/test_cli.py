import copy
import unittest

from atlas.archive import DEVICES
from atlas.cli_plan import plan
from atlas.core import ROOT, Task, read
from atlas.host import summarize
from atlas.policy import Device


class PublicInterface(unittest.TestCase):
    def test_unknown_target(self):
        t = Task("axpby", 512, 1024)
        dev = Device("other", "NVIDIA", 900, 31, 32)
        first = plan(t, dev)
        self.assertEqual((first["action"], first["proposal"]), ("probe", "b128w4s"))
        feedback = [dict(task=t.id, code=first["proposal"], baseline_us=94, candidate_us=101)]
        second = plan(t, dev, measurements=feedback)
        self.assertEqual((second["action"], second["proposal"]), ("retune", "b256w4s"))
        with self.assertRaises(ValueError):
            plan(t, dev, measurements=feedback * 2)
        self.assertEqual(second["deployment"], "keep")

    def test_simulation_cannot_activate(self):
        result = plan(Task("bias_relu", 377, 1031, stride=2), DEVICES["W6600"], simulate=True)
        self.assertEqual(result["deployment"], "keep")
        self.assertGreater(result["simulated_ratio"], 1.03)
        self.assertEqual(result["simulated_selection"], "b128w4s")

    def test_redistributed_payback(self):
        trace = read(ROOT / "traces/host-first.json")
        self.assertIsNone(summarize(trace)["application_payback"]["calls"])
        illegal = copy.deepcopy(trace)
        illegal["audit"]["cases"][1]["unique_writes"] = False
        with self.assertRaises(ValueError):
            summarize(illegal)
        illegal = copy.deepcopy(trace)
        illegal["wall_seconds"] = 0.01
        with self.assertRaises(ValueError):
            summarize(illegal)
