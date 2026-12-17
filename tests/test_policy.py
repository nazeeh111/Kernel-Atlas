import math
import unittest

from atlas.core import SCHEDULES, SPACE, Schedule, Task, emit
from atlas.policy import Atlas, Device, Label, Posterior, Prior, arms, select_probes


class Policy(unittest.TestCase):
    def setUp(self):
        self.device = Device("src", "A", 100, 1, 32)
        self.target = Device("dst", "B", 300, 3, 64)
        self.train = arms(Task("axpby", 64, 256))
        self.test = arms(Task("axpby", 96, 256))

    def prior(self, data):
        return Prior({self.device: [Label(a, x) for a, x in zip(self.train, data)]}, self.target)

    def test_vocabulary(self):
        self.assertEqual(len(SPACE), 21)
        self.assertEqual(len(SCHEDULES), 21)
        self.assertIn("#define BLOCK 64", emit("gemm", "b64w1p"))
        for op, key in (("gemm", "b64w1s"), ("unknown", "b64w1p"), ("axpby", "shell")):
            with self.assertRaises(ValueError):
                emit(op, key)
        with self.assertRaises(ValueError):
            Schedule(64, True, 0)
        for shape in [(0, 2), (2, -1), (65536, 65536)]:
            with self.assertRaises(ValueError):
                Task("axpby", *shape)

    def test_discard(self):
        choice = Atlas(self.prior([-1] * 21)).decide(self.test)
        self.assertEqual(choice.action, "discard")
        self.assertIsNone(choice.arm)

    def test_reuse(self):
        policy = Atlas(self.prior([1] + [0] * 20))
        pick = policy.decide(self.test)
        self.assertEqual(pick.action, "reuse")
        self.assertEqual(pick.arm, self.test[0])
        seen = [Label(pick.arm, 1.0)]
        self.assertEqual(policy.decide(self.test, seen).action, "retune")
        for _ in range(4):
            decision = policy.decide(self.test, seen)
            self.assertTrue(decision.arm.striped)
            seen.append(Label(decision.arm, 0.1))
        self.assertEqual(policy.decide(self.test, seen).action, "stop")

    def test_probe_and_retune(self):
        p = self.prior([0] * 21)
        policy = Atlas(p)
        first = policy.decide(self.test)
        self.assertEqual(first.action, "probe")
        second = policy.decide(self.test, [Label(first.arm, -0.5)])
        self.assertEqual(second.action, "retune")
        self.assertNotEqual(first.arm, second.arm)
        self.assertNotEqual(first.arm, policy.decide(self.test, failures={first.arm.id}).arm)
        self.assertGreater(Posterior(p, [Label(first.arm, 0.8)]).predict(first.arm)[0], 0.7)

    def test_holdout(self):
        with self.assertRaises(ValueError):
            Prior({self.device: []}, self.device)
        prior = self.prior([0] * 21)
        with self.assertRaises(ValueError):
            Atlas(prior, [Label(self.test[0], 0.5)]).decide(self.test)
        with self.assertRaises(ValueError):
            Label(self.test[0], math.nan)
        with self.assertRaises(ValueError):
            Posterior(prior, [Label(self.test[0], 0)] * 2)
        self.assertEqual(len(set(select_probes(prior, self.train, 4))), 4)
