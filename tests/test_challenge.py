"""Acceptance and disclosure checks on development traces and bounded fixtures."""

import copy
import math
import unittest
from hashlib import sha256

from atlas.archive import DEVICES, load_panel
from atlas.checks import equivalent
from atlas.core import Task
from atlas.experiment import point
from atlas.policy import Prior
from challenge.chooser import CAPS, Observation, Plan, paired_score, propose
from challenge.development import FOLDER
from challenge.evaluate import MODE, verify
from challenge.report import summarize
from challenge.runs import AGENTS, MODES, PAIRS, PROFILES, RES, stats


class LocalPolicy(unittest.TestCase):
    def test_discovery(self):
        inputs = {
            k: [j * (i + 1) for i in range(7)]
            for k, j in (("compiled", 3.0), ("vendor", 2.0), ("generated", 1.0))
        }
        self.assertAlmostEqual(paired_score(inputs), math.log(2.0))
        inputs["generated"][2] = 0.0
        with self.assertRaises(ValueError):
            paired_score(inputs)
        with self.assertRaises(ValueError):
            Observation("ref", 0.02, float("nan"))

    def test_local_prefix(self):
        calls = []

        def trial(t, a):
            calls.append(a.id)
            return Observation(a.id, 1.0, None if len(calls) == 1 else 0.12)

        tasks = [Task("axpby", 7, 37), Task("axpby", 8, 29), Task("transpose", 15, 12)]
        prior = Prior({}, DEVICES["W6600"])

        def compute(caps):
            calls.clear()
            return propose(
                tasks, prior, Plan(21.0, 0.2), trial, setup_s=1.5, mean_build_s=0.8, caps=caps
            )

        initial = compute((4,))
        result = compute(CAPS)
        self.assertEqual(len(set(calls)), len(calls))
        self.assertEqual(result["deployment"], "keep")
        equivalent(initial["path"], result["path"][: len(initial["path"])])
        equivalent(initial["checkpoints"][0], result["checkpoints"][0])
        self.assertEqual({r["task"] for r in result["path"][: len(tasks)]}, {t.id for t in tasks})
        self.assertIsNone(result["path"][0]["estimate"])
        self.assertEqual(result["checkpoints"][-1]["known_s"], len(calls) + 1.5)
        for stage in result["checkpoints"]:
            for task, offer in stage["offers"].items():
                if offer is not None:
                    self.assertTrue(
                        any(
                            q["task"] == task and q["code"] == offer and q["estimate"] is not None
                            for q in result["path"][: stage["spent"]]
                        )
                    )

    def test_wrong_measurement(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            propose(
                [Task("gemm", 3, 5, 7)],
                Prior({}, DEVICES["W6600"]),
                Plan(12.0, 0.0),
                lambda t, a: Observation("wrong", 1.0, 0.0),
                setup_s=2.0,
                mean_build_s=0.8,
            )

    def test_real_development(self):
        sample = load_panel(FOLDER / "46117-255-0.json.gz")["run"]
        verify(sample)
        for cap in CAPS:
            row = stats(sample, cap)
            self.assertGreater(
                row["marginal_first_seconds"], point(sample, cap)["marginal_first_seconds"]
            )
            self.assertLessEqual(row["marginal_first_seconds"], row["gpu_seconds"])
            self.assertEqual(row["tokens"], 0)
            self.assertEqual(row["probe_seconds"], 0)
        bad = copy.deepcopy(sample)
        event = next(
            r for f in bad["families"] for t in f["tasks"] for r in t["history"] if not r["failed"]
        )
        event["estimate"] += 1.0
        with self.assertRaises(ValueError):
            verify(bad)


class Endpoints(unittest.TestCase):
    def test_seeds(self):
        expected = [
            (
                device,
                int(sha256(f"{RES['previous']}/{device}/final/{i}".encode()).hexdigest()[:7], 16),
            )
            for device in PROFILES
            for i in range(4)
        ]
        self.assertEqual(expected, list(PAIRS))
        self.assertEqual(len(MODES), 17)
        self.assertEqual(len(set(PAIRS)), 8)

    def test_every_agent_required(self):
        points = [
            dict(
                policy=m,
                checkpoint=c,
                speed=1.04,
                coverage=0.25,
                gpu_seconds=260.0 if m == MODE else 600.0,
                source_seconds=1400.0 if m == MODE else 0.0,
                tokens=0 if m == MODE else 500,
            )
            for m in MODES
            for c in CAPS
        ]
        agents = {p["policy"]: p for p in points if p["policy"] in AGENTS and p["checkpoint"] == 16}
        first = summarize(points, agents)
        self.assertTrue(first["marginal"])
        self.assertFalse(first["cold"])
        agents["portfolio"]["speed"] = 1.04001
        self.assertFalse(summarize(points, agents)["marginal"])
        mismatched = copy.deepcopy(agents)
        mismatched["portfolio"]["speed"] = 1.0
        with self.assertRaises(ValueError):
            summarize(points, mismatched)
        with self.assertRaises(ValueError):
            summarize(points[:-1], agents)
        with self.assertRaises(ValueError):
            summarize(points, {})


class ReportIntegrity(unittest.TestCase):
    def test_tie_never_uses_close_enough(self):
        from challenge.runs import strict

        a = dict(
            policy=MODE,
            checkpoint=16,
            speed=1.05,
            coverage=0.25,
            gpu_seconds=260.0,
            source_seconds=1400.0,
            tokens=0,
        )
        b = dict(a, policy="evolution", gpu_seconds=600.0, source_seconds=0.0, tokens=500)
        for delta in (1e-11, 1e-14):
            edited = dict(b, speed=b["speed"] + delta)
            equivalent(b, edited)
            with self.assertRaisesRegex(ValueError, "strict comparisons"):
                strict([a, b], [a, edited])
        strict([a, b], [dict(a), dict(b)])

    def test_cannot_skip_checks_or_refund_a_gate(self):
        from atlas.experiment import SOURCE
        from atlas.simulator import Scenario, load_tasks
        from challenge.continuation import check_gate

        run = load_panel(FOLDER / "46117-255-0.json.gz")["run"]
        gate = next(
            e
            for f in run["families"]
            for t in f["tasks"]
            for e in t["confirmations"]
            if e["checkpoint"] == 16
        )
        t = next(t for t in load_tasks("test") if t.id == gate["task"])
        sc = Scenario("W6600", 46117, load_panel(SOURCE)["calibration"])
        check_gate(t, gate["code"], gate, sc)
        for m in (
            dict(checks=[]),
            dict(gpu_seconds=-2.0),
            dict(accepted=not gate["accepted"]),
            dict(speed=7.0),
        ):
            with self.assertRaises(ValueError):
                check_gate(t, gate["code"], dict(gate, **m), sc)

    def test_physical_invocation_and_cache_hit(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from atlas.core import ROOT, read, save
        from atlas.model import CODES, Model
        from challenge.journal import LoggedModel, reconcile

        r = read(next((ROOT / "traces/development/receipts").glob("*.json")))
        question = r["query"]
        entry = question["device"], 46117, question["policy"]
        key = entry + (r["key"],)
        with TemporaryDirectory() as d:
            folder = Path(d)
            receipts = folder / "model"
            receipts.mkdir()
            eventlog = folder / "journal.json"
            logger = LoggedModel(receipts, None, None, eventlog, "demo")
            logger.context = entry

            def fixture(self, q):
                equivalent(question, q)
                # A local fixture write represents the boundary of a successful
                # subprocess. No inference is made by this unit test.
                saved = dict(r, elapsed_s=0.0000001)
                save(self.folder / (r["key"] + ".json"), saved)
                return CODES[saved["answer"]], saved

            with patch.object(Model, "ask", fixture):
                logger.ask(question)
            logger.context = (question["device"], 46011, entry[-1])
            logger.ask(question)
            refs = [key, logger.context + (r["key"],)]
            log = read(eventlog)
            audit = reconcile(log, "demo", receipts, refs)
            self.assertEqual((audit["starts"], audit["cache_hits"]), (1, 1))
            self.assertEqual(audit["measured_tokens"], r["usage"]["total"])
            fake = copy.deepcopy(log)
            fake["events"][0]["cache_hit"] = True
            with self.assertRaisesRegex(ValueError, "cache entry"):
                reconcile(fake, "demo", receipts, refs)
            retry = copy.deepcopy(log)
            retry["events"].insert(0, dict(log["events"][0], outcome="interrupted", elapsed_s=None))
            for idx, ev in enumerate(retry["events"]):
                ev["index"] = idx
            result = reconcile(retry, "demo", receipts, refs)
            self.assertEqual(result["starts"], 2)
            self.assertEqual(result["token_reserve"], r["usage"]["input"] + 3)
            self.assertEqual(result["missing_runtime"], 1)
            with self.assertRaises(ValueError):
                reconcile(dict(log, events=log["events"][:1]), "demo", receipts, refs)
