import math
import unittest

from crossed.spending import last_affordable


class Prefixes(unittest.TestCase):
    def setUp(self):
        self.points = [
            dict(checkpoint=4, gpu_seconds=210.0, tokens=0, speed=1.04, accepted=8),
            dict(checkpoint=8, gpu_seconds=260.0, tokens=12, speed=1.02, accepted=7),
            dict(checkpoint=16, gpu_seconds=300.0, tokens=23, speed=1.05, accepted=9),
        ]

    def test_select_latest_and_retain_all_work(self):
        z = last_affordable(self.points, 283.0, 6144)
        self.assertEqual(z["checkpoint"], 8)
        self.assertEqual(z["attainable_speed"], 1.02)
        self.assertEqual(z["attainable_admissions"], 7)
        self.assertEqual(z["later_tokens"], 11)
        self.assertEqual(z["later_worker_s"], 40)
        self.assertEqual(z["measured_prefix_s"], 300)
        self.assertEqual(last_affordable(self.points, 300.0, 22)["checkpoint"], 8)
        self.assertEqual(last_affordable(self.points, 300.0, 23)["checkpoint"], 16)
        self.assertEqual(last_affordable(self.points, 300.0, 0)["checkpoint"], 4)
        self.assertEqual(
            last_affordable(self.points, math.nextafter(300.0, 0), 23)["checkpoint"], 8
        )

    def test_unaffordable_fallback(self):
        z = last_affordable(self.points, 200.0, 6144)
        self.assertFalse(z["feasible"])
        self.assertEqual(z["attainable_speed"], 1.0)
        self.assertEqual(z["attainable_admissions"], 0)
        self.assertEqual(z["later_worker_s"], 300.0)
        self.assertEqual(z["later_tokens"], 23)

    def test_invalid_prices(self):
        for rows in (self.points[:2], list(reversed(self.points))):
            with self.assertRaises(ValueError):
                last_affordable(rows, 300, 23)
        for kwargs in (
            dict(gpu_seconds=0.0),
            dict(tokens=5),
            dict(tokens=True),
            dict(gpu_seconds=math.nan),
        ):
            with self.assertRaises(ValueError):
                last_affordable(self.points[:2] + [dict(self.points[-1], **kwargs)], 300, 23)
