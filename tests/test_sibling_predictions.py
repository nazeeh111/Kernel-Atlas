"""Use original purchases but never allow a task to supply its own forecast."""

import copy
import unittest

from atlas.archive import DEVICES, load_panel
from atlas.core import SCHEDULES, read
from atlas.experiment import SOURCE
from atlas.policy import Prior, arms
from atlas.simulator import source_labels
from crossed import evidence, predict
from crossed import frame as f
from crossed import prediction_eval as evaluate


class Forecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = source_labels(load_panel(SOURCE))
        cls.d = DEVICES["H100"]
        cls.case = evidence.episode((*f.DRAWS[0], f.CANDIDATE), read(f.LOCK)["root"])
        cls.log = list(predict.observations(cls.case))

    def test_unchanged_by_last_measurement(self):
        a = predict.predict(self.d, self.sources, iter(self.log))
        replay = copy.deepcopy(self.log)
        replay[-1]["failed"] = True
        replay[-1]["estimate"] = None
        b = predict.predict(self.d, self.sources, iter(replay))
        self.assertEqual(a["forecasts"], b["forecasts"])
        self.assertEqual(len(a["forecasts"]), 18)
        self.assertEqual(sum(x["first"] for x in a["purchases"]), 6)
        for row in a["forecasts"]:
            self.assertNotIn(row["task"], {x[0] for x in row["earlier"]})
            self.assertLessEqual(len(row["earlier"]), 3)
            for r in row["forecasts"]:
                if len(row["earlier"]) == 1:
                    self.assertEqual(r["pilot"], r["online"])

    def test_repeated_and_future_rejected(self):
        data = copy.deepcopy(self.log)
        data[1], data[2] = data[2], data[1]
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            predict.predict(self.d, self.sources, iter(data))
        a = copy.deepcopy(self.case)
        a["allocation"]["path"][0]["task"] = "forged"
        with self.assertRaises(ValueError):
            list(predict.observations(a))

    def test_failed_pilot(self):
        a = predict.TASKS[0]
        b = next(t for t in predict.TASKS if t.op == a.op and t.id != a.id)
        pilot = (a, arms(a)[0], None)
        old, weighted = Prior(self.sources, self.d, "source"), Prior(self.sources, self.d)
        result = predict.forecast(b, old, weighted, [pilot])
        self.assertTrue(all(x["pilot"] == x["online"] == x["specs"] for x in result))
        for task, past in ((a, [pilot]), (b, [pilot, pilot]), (b, [])):
            with self.assertRaises(ValueError):
                predict.forecast(task, old, weighted, past)

    def test_invalid_first_choice_remains_visible(self):
        rows = [dict(code=k, pilot=-float(i)) for i, k in enumerate(SCHEDULES)]
        truth = [None, 1.0, 2.0] + [0.0] * (len(rows) - 3)
        result = evaluate.metrics(rows, truth, "pilot")
        self.assertTrue(result["top_invalid"])
        self.assertEqual(result["regret"], 1.0)
        with self.assertRaises(ValueError):
            evaluate.metrics(rows, [None] * len(rows), "pilot")
        with self.assertRaises(ValueError):
            evaluate.metrics(rows, truth[:-1], "pilot")
