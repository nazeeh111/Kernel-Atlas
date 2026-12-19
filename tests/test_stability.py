"""Regression tests for the conditional measurement protocol on toy observations."""

from __future__ import annotations

import math
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from atlas.metrics import lower_median
from stability import inputs, law, rebuild, summary


class Probability(TestCase):
    def test_inverse_order_statistic_and_margins(self):
        self.assertEqual(8, lower_median(range(1, 32), 0.05 / 12))
        self.assertEqual(
            (True,) * 6,
            summary.price_check((1.0, 3, 4.0, 20, 1.0), (1.0, 3, 10.0, 40, 0.0)),
        )
        self.assertEqual(
            (True,) * 5 + (False,),
            summary.price_check((1.0, 3, 5.0, 20, 1.0), (1.0, 3, 10.0, 40, 0.0)),
        )
        for i, v in enumerate(
            (math.nextafter(1.0, 0.0), 2, math.nextafter(5.0, 10.0), 21)
        ):
            a = [1.0, 3, 5.0, 20, 1.0]
            a[i] = v
            r = summary.price_check(a, (1.0, 3, 10.0, 40, 0.0))
            self.assertFalse(r[i])
            self.assertFalse(r[4])
        with self.assertRaises(ValueError):
            summary.price_check((1.0, 3, 4.0, 0, 1.0), (1.0, 3, 10.0, 0, 0.0))

    def test_candidate_noise_is_shared_by_references(self):
        x = law.trial_cells(1.03, 1.03, 1.0, 0.015)
        # At the boundary, all six orders of three independent errors are
        # equiprobable. Both pass iff the candidate shock is smallest.
        for actual, expected in zip(x, (1 / 3, 1 / 6, 1 / 6, 1 / 3), strict=True):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(law.admission((1, 0, 0, 0)), 1.0)
        self.assertEqual(law.admission((0, 0, 0, 1)), 0.0)
        exact = (sum(math.comb(31, i) for i in range(8)) / 2**31) ** 2
        self.assertAlmostEqual(
            law.probability([1.03, 2.0, 1.0], 0.015), exact, places=14
        )
        self.assertNotEqual(law.admission(x), exact**2)
        self.assertLess(law.probability([0.8, 0.7, 1.0], 0.02), 1e-20)
        with self.assertRaises(ValueError):
            law.probability([1.0, 0.9, 0.0], 0.01)

    def test_cancel_only_under_shared_observations(self):
        prob = {"a": 0.4, "b": 0.8}
        self.assertEqual(law.coverage_match(["a"], ["a"], prob, True), 1)
        self.assertAlmostEqual(law.coverage_match(["a"], ["a"], prob, False), 0.76)
        self.assertAlmostEqual(law.coverage_match(["a"], ["b"], prob, True), 0.52)
        self.assertAlmostEqual(law.coverage_match([], ["b"], prob, True), 0.2)

    def test_exact_confidence_bound(self):
        self.assertAlmostEqual(law.lower(4, 4, 0.05), 0.05**0.25)
        self.assertAlmostEqual(law.lower(1, 4, 0.05), 1 - 0.95**0.25)
        self.assertEqual(law.lower(0, 2048, 0.05), 0.0)
        self.assertAlmostEqual(law.upper_tail(3, 5, 0.5), 0.5)
        self.assertLess(law.lower(1946, 2048, summary.ALPHA), 0.95)
        self.assertGreater(law.lower(2047, 2048, summary.ALPHA), 0.95)
        self.assertEqual(
            summary.fastest({"a": (1.0, 2, 4.0), "b": (1.0, 2, 3.0)}, ["a", "b"]), "b"
        )
        self.assertEqual(
            summary.fastest({"a": (1.0, 2, 4.0), "b": (1.0, 1, 3.0)}, ["a", "b"]), "a"
        )

    def test_cohort_and_odd_extents(self):
        scenarios = inputs.scenarios()
        self.assertEqual(len(scenarios), 23)
        self.assertEqual(sum(len(c["agents"]) for c in scenarios), 81)
        self.assertTrue(all(c["fixed"] in c["agents"] for c in scenarios))
        self.assertEqual(sum(c["was_passed"] for c in scenarios), 3)
        positions = []
        for stage in rebuild.STAGES:
            _, pairs, jobs = rebuild.requests(8, stage, [(inputs.TASKS[0], "b128w4s")])
            self.assertEqual(len(jobs), 20)
            self.assertEqual(
                [(t.cols, t.stride) for t, *_ in jobs[10:19]],
                [(n, k) for n in (511, 512, 513) for k in (1, 2, 3)],
            )
            positions.append([row[2] for row in jobs])
            self.assertEqual(pairs[0][1], "b128w4s")
        self.assertFalse(set(positions[0]) & set(positions[1]))


@skipUnless(find_spec("numpy"), "requires NumPy")
class Repeat(TestCase):
    def test_distinct_streams_and_gate_oracle(self):
        from statistics import median

        from atlas.metrics import compare
        from stability import clock

        c = {"profile": "fixture", "seed": 3782, "cap": 16}
        s = clock.stream(c, "toy", "agent")
        self.assertNotEqual(s, clock.stream(c, "toy", "other"))
        self.assertNotEqual(s, clock.stream(c | {"cap": 8}, "toy", "agent"))
        t = clock.draw(s, [1.05, 1.075, 1.0], 0.02, n=100)
        raw, score, price = clock.measure(t)
        for i, block in enumerate(t.tolist()):
            outcomes = []
            for start in (0, 31):
                rows = block[start : start + 31]
                timing = dict(
                    zip(
                        ("vendor", "compiled", "generated"),
                        zip(*rows, strict=True),
                        strict=True,
                    )
                )
                outcomes.append(
                    compare(timing, alpha=0.05 / 6, require_vendor=True)["passes"]
                )
            self.assertEqual(bool(raw[i]), all(outcomes))
            med = list(map(median, zip(*block[62:], strict=True)))
            self.assertEqual(score[i], min(med[:2]) / med[2])
            self.assertAlmostEqual(price[i], math.fsum(map(sum, block)) * 1e-6)

    def test_failure_stays_charged_and_score_disjoint(self):
        import numpy as np

        from stability import clock

        t = np.ones((5, 103, 3))
        t[:, :62, :2] = 1.03
        t[:, 62:, :2] = 0.875
        t[0, :7, 0] = 0.9
        t[1, :8, 0] = 0.9
        t[2, 31:39, 1] = 0.9
        t[3, 31:38, 0] = 0.9
        t[4, 62:, :2] = 5.0
        b, g, s = clock.measure(t)
        self.assertEqual(b.tolist(), [True, False, False, True, True])
        self.assertEqual(g[0], 0.875)
        self.assertGreater(s[1], 0.0)
        self.assertEqual(g[-1], 5.0)
        with self.assertRaises(ValueError):
            clock.measure(t[:, :102])
        for bad in (0.0, math.inf, math.nan, -1.0):
            t[0, 0, 1] = bad
            with self.assertRaises(ValueError):
                clock.measure(t)

    def test_same_program_two_associations(self):
        import numpy as np

        from stability import clock

        t = inputs.TASKS[0]
        k = inputs.offer_key(t, "b128w4s")
        x = {"worker": 20.0, "terminal_launch": 3.0, "offered": {t: "b128w4s"}}
        p = {
            k: {
                "a": (np.array([False]), np.array([3.0]), np.array([1.5])),
                "b": (np.array([True]), np.array([2.0]), np.array([3.5])),
            }
        }
        common = clock.point_vectors(x, p, "b", "shared", n=1)
        solo = clock.point_vectors(x, p, "b", "separate", n=1)
        self.assertEqual(common, {"speed": [1.0], "mask": [0], "worker": [18.5]})
        self.assertAlmostEqual(solo["speed"][0], 2 ** (1 / 24))
        self.assertEqual((solo["mask"], solo["worker"]), ([1], [20.5]))


class VerificationBoundaries(TestCase):
    def test_proof_tracking_and_build_identity(self):
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from atlas import ir
        from atlas.core import ROOT, file_hash

        pairs = [("bias_relu", "b128w4s")]
        gpu = 'target triple = "nvptx64-nvidia-cuda"\ndefine ptx_kernel void @atlas_bias_relu_b128w4s(i32 %k) {\n  ret void\n}\n'
        headers, bridge = ir.bridge(pairs)
        with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp)
            data = {
                "device.ll": gpu,
                "kernels.cu": ir.unit(pairs),
                "host.ll": ir.lower_to_host(gpu, pairs),
                "prototypes.h": headers,
                "registry.inc": bridge,
                "kernels.ptx": "sample",
                "replay": "example",
                "lanes.o": "object",
                "llc": "compiler",
            }
            for f, text in data.items():
                (folder / f).write_text(text)
            keys = {
                "ir": "device.ll",
                "host_ir": "host.ll",
                "binary": "replay",
                "ptx": "kernels.ptx",
                "ptx_compiler": "llc",
                "bridge": "registry.inc",
                "unit": "kernels.cu",
            }
            b = {k: file_hash(folder / v) for k, v in keys.items()}
            b.update(
                kernels=1,
                engine="clang-cuda-device-ir",
                sdk_shim=file_hash(ROOT / "kernels/frontend.h"),
                flags=["-ffp-contract=off", "--cuda-device-only"],
            )
            proof = {
                "build": b,
                "device_ir": gpu,
                "prototypes": file_hash(folder / "prototypes.h"),
                "object": file_hash(folder / "lanes.o"),
            }
            rebuild.verify_build(pairs, proof, "ir", folder / "kernels.ptx")
            rebuild.verify_files(folder, pairs, "ir", proof, folder / "llc")
            for name, original in data.items():
                (folder / name).write_text(original + "!")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    rebuild.verify_files(folder, pairs, "ir", proof, folder / "llc")
                (folder / name).write_text(original)
            for key in ("ir", "host_ir", "bridge"):
                prev = b[key]
                b[key] = sha256(b"unexpected").hexdigest()
                with self.subTest(key=key), self.assertRaises(ValueError):
                    rebuild.verify_build(pairs, proof, "ir", folder / "kernels.ptx")
                b[key] = prev
            b.pop("ptx_compiler")
            with self.assertRaises(ValueError):
                rebuild.verify_build(pairs, proof, "ir", folder / "kernels.ptx")

    def test_failed_build_before_retry_keeps_cost(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from atlas.core import read

        def broken(index, tick):
            tick()
            raise RuntimeError("fixture")

        with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            idx = Path(tmp) / "starts.json"
            journal = {"lock": "root", "events": []}
            with (
                patch.object(rebuild.time, "monotonic", side_effect=[1.0, 2.0, 8.0]),
                self.assertRaises(RuntimeError),
            ):
                rebuild.append_attempt(journal, idx, "ir-8", broken)
            self.assertEqual(read(idx), journal)
            self.assertEqual(journal["events"][0]["state"], "failed")
            self.assertEqual(journal["events"][0]["known_s"], 7.0)
            journal["events"].append(
                {"stage": "ir-8", "id": 1, "state": "interrupted", "known_s": 2.0}
            )
            journal["events"].append(
                {"stage": "ir-8", "id": 2, "state": "complete", "known_s": 3.0}
            )
            _, cost = rebuild.audit_journal(journal, "root", ["ir-8"])
            self.assertEqual(cost["known_wall_s"], 12.0)
            self.assertEqual((cost["failed"], cost["unknown_remainders"]), (1, 1))
            journal["events"][0]["known_s"] = 0.0
            with self.assertRaises(ValueError):
                rebuild.audit_journal(journal, "root", ["ir-8"])

    def test_two_gate_integrals(self):
        from stability import validate

        for t in (
            [1.0, 1.0, 1.0],
            [1.03, 1.03, 1.0],
            [1.05, 1.04, 1.0],
            [1.06, 3.0, 1.0],
            [1.6, 1.6, 1.0],
        ):
            for sigma in (0.015, 0.04, 0.08):
                self.assertAlmostEqual(
                    law.probability(t, sigma), validate.gate_law(t, sigma), places=10
                )
        k = validate.critical()
        self.assertEqual(k, 1977)
        self.assertLess(law.lower(k - 1, inputs.REPS, summary.ALPHA), 0.95)
        self.assertGreater(law.lower(k, inputs.REPS, summary.ALPHA), 0.95)

    def test_rehashed_wrong_length_fails(self):
        import copy

        from stability import validate

        n = inputs.REPS
        modes = {
            k: {"example": {"speed": [1.0] * n, "mask": [0] * n, "worker": [2.0] * n}}
            for k in inputs.ASSOCIATIONS
        }
        panel = {
            "series": modes,
            "scenario": {"points": {"example": {}}},
            "repetitions": n,
        }
        validate.verify_dimensions(panel)
        for k in ("mask", "worker", "speed"):
            bad = copy.deepcopy(panel)
            v = bad["series"]["shared"]["example"][k]
            v.append(v[-1])
            with self.assertRaises(ValueError):
                validate.verify_dimensions(bad)

    @skipUnless(find_spec("numpy"), "requires NumPy")
    def test_independent_stream_replay(self):
        import numpy as np

        from stability import clock, validate

        seed = "112233"
        means = [1.05, 1.07, 1.0]
        times = clock.draw(seed, means, 0.02)
        ok, ratio, price = clock.measure(times)
        case = {
            "admissions": np.packbits(ok, bitorder="little").tobytes().hex(),
            "triplets": times[0].tolist(),
        }
        observed, elapsed = validate.replay(seed, means, 0.02, case)
        np.testing.assert_allclose(np.where(ok, ratio, 1.0), observed, rtol=1e-13)
        np.testing.assert_allclose(price, elapsed, rtol=1e-13)
        forged = bytearray.fromhex(case["admissions"])
        forged[32] ^= 2
        with self.assertRaises(ValueError):
            validate.replay(seed, means, 0.02, case | {"admissions": forged.hex()})
        with self.assertRaises(ValueError):
            validate.replay(seed, means, 0.02, case | {"triplets": times[1].tolist()})
