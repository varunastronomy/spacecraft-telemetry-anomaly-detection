"""Check evaluation behavior that can otherwise inflate the reported results."""
import unittest

import numpy as np
import pandas as pd

from benchmark import esa_chronological
from data import Segment
from metrics import confirmed_alarms, event_counts
from models import erase_bursts, windows


class BenchmarkTest(unittest.TestCase):
    def test_forecast_history_excludes_current_and_future(self):
        data = np.arange(21, dtype=np.float32)
        original, _, valid = windows(data)
        data[8:] = 999
        changed, _, _ = windows(data)
        np.testing.assert_equal(original[:9], changed[:9])
        self.assertFalse(valid[:4].any())
        self.assertTrue(valid[4])

    def test_event_matches_do_not_point_adjust_or_count_a_long_alert_twice(self):
        truth = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=bool)
        score = np.array([0, 0, 0, 2, 2, 2, 2, 2], dtype=float)
        alert = confirmed_alarms(score, 1)
        self.assertFalse(alert[3])
        self.assertEqual(event_counts(truth, alert), (2, 1, [0]))
        delayed = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=bool)
        self.assertEqual(event_counts(truth, delayed), (2, 1, [1]))

    def test_gap_stress_replays_without_modifying_source(self):
        values = np.arange(192, dtype=np.float32)
        result = erase_bursts(values, 99)
        np.testing.assert_equal(result, erase_bursts(values, 99))
        self.assertTrue(np.isnan(result).any())
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_equal(result[np.isfinite(result)], values[np.isfinite(result)])

    def test_esa_chronological_split_excludes_straddling_segments(self):
        rows = [Segment(str(i), "a", np.ones(12), pd.Timestamp(i, unit="h", tz="UTC"),
                        pd.Timestamp(i + (2 if i == 5 else 0), unit="h", tz="UTC"), False, True)
                for i in range(10)]
        fit, calibration, test, dropped = esa_chronological(rows)
        self.assertEqual(dropped, 1)
        self.assertLess(max(r.end for r in fit), min(r.start for r in calibration))
        self.assertLess(max(r.end for r in calibration), min(r.start for r in test))


if __name__ == "__main__":
    unittest.main()
