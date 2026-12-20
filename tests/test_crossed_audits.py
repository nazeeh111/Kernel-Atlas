import copy
import math
import unittest

from atlas.core import read
from crossed import frame as f
from crossed import losses, reconfirm
from stability import inputs


class Audit(unittest.TestCase):
    def test_archived_stream_and_mismatched_owner(self):
        profile, seed = f.DRAWS[-1]
        root = read(f.LOCK)["root"]
        case = reconfirm.original(root, profile, seed, "minimal")
        panel = inputs.unpack(reconfirm.prior_paths()[profile, seed])["panel"]
        reconfirm.check_panel(panel, case, full=False)
        tampered = copy.deepcopy(panel)
        first = next(iter(tampered["offers"].values()))
        draw = next(iter(first["owners"].values()))
        draw["seed"] = "0" * 32
        with self.assertRaises(ValueError):
            reconfirm.check_panel(tampered, case, full=False)
        wrong = copy.deepcopy(panel)
        wrong["series"]["shared"]["budgeted"]["mask"][55] ^= 1
        with self.assertRaises(ValueError):
            reconfirm.check_panel(wrong, case, full=False)

    def test_source_export_uses_direct_attribution(self):
        from atlas.archive import load_panel
        from atlas.core import ROOT
        from atlas.experiment import point
        from challenge.runs import stats
        from crossed import evidence, specialize

        trace = evidence.episode((*f.DRAWS[-1], "budgeted"), read(f.LOCK)["root"])
        receipt = load_panel(ROOT / "traces/challenge/rebuilds/checkpoint-16.json.gz")
        direct = point(trace, 16)
        charged = stats(trace, 16)
        self.assertGreater(charged["marginal_first_seconds"], direct["marginal_first_seconds"])
        files, choices = specialize.export_choices(trace, receipt["proof"])
        self.assertEqual(sum(c["source"] is not None for c in choices), charged["accepted"])
        self.assertEqual(set(files), {x["source"] for x in choices if x["source"]})
        self.assertTrue(all(x["gpu_action"] == "keep" for x in choices))

    def test_missed_schedules_are_disjoint(self):
        a = dict(speed=1.0, offered=None, accepted=False, winner="incumbent")
        b = dict(speed=1.1, offered="a", winner="a", accepted=True)
        self.assertEqual(losses.reason(a, b, {}), "not purchased")
        with self.assertRaises(ValueError):
            losses.reason(a, b, {"a": False})
        seen = {"a": True}
        self.assertEqual(losses.reason(a, b, seen), "measured, no offer")
        self.assertEqual(
            losses.reason(dict(a, offered="other"), b, seen), "measured, rejected alternative"
        )
        admitted = dict(a, offered="other", winner="other", accepted=True)
        self.assertEqual(losses.reason(admitted, b, seen), "measured, admitted alternative")
        self.assertEqual(
            losses.reason(dict(admitted, speed=0.999), a, seen), "slower than fallback"
        )
        self.assertEqual(losses.reason(a, a, seen), "tie")
        self.assertEqual(losses.reason(b, a, seen), "faster")
        with self.assertRaises(ValueError):
            losses.reason(dict(a, offered="a"), b, seen)

    def test_gap_includes_all_fallbacks(self):
        data = [
            dict(
                profile=p,
                seed=s,
                task=t,
                classification="tie",
                reference_admitted=False,
                candidate_admitted=False,
                delta_log_speed=0.0,
            )
            for p, s in f.DRAWS
            for t in inputs.TASKS
        ]
        data[0].update(
            reference_admitted=True,
            classification="not purchased",
            delta_log_speed=-math.log(2),
            reference_measured=False,
            extra_purchase=True,
            recovered_schedule=False,
            matched_after_extension=True,
        )
        expected = dict(speed_ratio=2 ** (-1 / 552), coverage_gap=-1 / 552)
        out = losses.diagnose(data, expected)
        self.assertEqual(out["slower"]["unmeasured"], 1)
        self.assertEqual(out["classification"]["tie"], 551)
        self.assertEqual(out["lost_admissions"]["matched_after_extension"], 1)
        self.assertEqual(out["lost_admissions"]["recovered_schedule"], 0)
        with self.assertRaises(ValueError):
            losses.diagnose(data, dict(expected, speed_ratio=0.5))
        with self.assertRaises(ValueError):
            losses.diagnose(data[1:], expected)


class ReviewRegressions(unittest.TestCase):
    def test_shared_archive_threshold(self):
        from crossed import comparison
        from crossed.criteria import compare

        a = dict(gpu_seconds=100, source_seconds=1000, tokens=0, accepted=4, speed=1.0)
        b = dict(a, gpu_seconds=300)
        self.assertEqual(comparison.minimum(a, b), 10)
        self.assertFalse(compare(a, b, 9)["joint"])
        self.assertTrue(compare(a, b, 10)["joint"])
        self.assertIsNone(comparison.minimum(a, dict(b, gpu_seconds=200)))
        self.assertEqual(comparison.minimum(a, dict(b, source_seconds=0)), 20)
        self.assertEqual(comparison.minimum(a, dict(b, source_seconds=2000)), 1)

    def test_price_changes_joint_bit_below_scalar_tolerance(self):
        from crossed import comparison

        x = {
            m: dict(gpu_seconds=200.0, source_seconds=0, tokens=1000, accepted=4, speed=1.0)
            for m in f.MODES
        }
        x["budgeted"].update(gpu_seconds=100.0, tokens=0, source_seconds=1000.0)
        y = copy.deepcopy(x)
        y["budgeted"]["gpu_seconds"] += 1e-13
        self.assertNotEqual(comparison.signature(x), comparison.signature(y))

    def test_replay_reranks_and_rechecks_every_bit(self):
        # Deliberate changes smaller than the scalar tolerance.
        original = {m: (1.0, 5, 200.0, 800, 0.0) for m in f.AGENTS}
        original["budgeted"] = (1.0, 5, 100.0, 0, 1000.0)
        reconfirm.agree(original, dict(original))
        for name, other in (
            ("portfolio", (1.0 + 1e-13, 5, 200.0, 800, 0.0)),
            ("budgeted", (1.0 - 1e-13, 5, 100.0, 0, 1000.0)),
            ("budgeted", (1.0, 5, 100.0 + 1e-13, 0, 1000.0)),
            ("portfolio", (1.0, 5, 200.0 - 1e-13, 800, 0.0)),
        ):
            changed = {**original, name: other}
            with self.assertRaisesRegex(ValueError, "strict decision"):
                reconfirm.agree(original, changed)

    def test_ranking_is_derived_and_comparison_complete(self):
        import tempfile
        from pathlib import Path

        from atlas.core import save
        from scripts.report import table

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for filename in (
                "decisions.json.gz",
                "application.json",
                "application.csv",
                "groups.csv",
                "bridge.csv",
                "stopping.csv",
                "losses.csv",
            ):
                (folder / filename).touch()
            table(
                folder / "points.csv",
                [
                    dict(
                        policy=m,
                        seed=s,
                        profile=p,
                        checkpoint=16,
                        archive="available",
                        speed=1.01 if m == "portfolio" else 1.0,
                        accepted=7,
                        gpu_seconds=100,
                        tokens=100,
                        source_seconds=0,
                    )
                    for p, s in f.DRAWS
                    for m in f.AGENTS
                ],
            )
            save(folder / "summary.json", {"uncertainty": {"draw": {"winner": "minimal"}}})
            with self.assertRaisesRegex(ValueError, "missing"):
                reconfirm.verify_selection(folder)
            (folder / "comparisons.csv").touch()
            with self.assertRaisesRegex(ValueError, "ranking"):
                reconfirm.verify_selection(folder)
            save(folder / "summary.json", {"uncertainty": {"draw": {"winner": "portfolio"}}})
            self.assertEqual(reconfirm.verify_selection(folder), "portfolio")
