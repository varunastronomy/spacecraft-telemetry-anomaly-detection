"""Regression coverage for the operational telemetry replay contract."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from audit_shadow import audit
from alert_policy import Alarm, ChannelState, Rule, apply_rule, rolling_scores
from metrics import confirmed_alarms
from models import Forecaster, scores
from shadow import FIELDS, activate, active, replay, snapshot
from telemetry import Scale


def profile(path, name, threshold=1.):
    source = {
        "schema": 1, "name": name, "timebase": "synthetic_sample_clock", "epoch": "2000-01-01T00:00:00Z",
        "monitor": {"min_coverage": .85, "max_outside_reference": .15, "alert_events_per_1000": .2,
                    "min_scored_samples": 1},
        "channels": {"a": {"unit": "normalized", "cadence_ms": 1000, "jitter_ms": 0,
                           "center": 0., "spread": 1., "reference": {"low": -1., "high": 1.},
                           "rule": {"threshold": threshold, "confirm": 2, "release": 1}},
                     "b": {"unit": "normalized", "cadence_ms": 1000, "jitter_ms": 0,
                           "center": 0., "spread": 1., "reference": {"low": -1., "high": 1.},
                           "rule": {"threshold": threshold, "confirm": 2, "release": 1}}}
    }
    path.write_text(json.dumps(source))
    return path


def row(index, value, channel="a", unit="normalized"):
    return f"2000-01-01T00:00:{index:02d}Z", channel, unit, value


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    return path


class ShadowTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.registry = self.root / "registry"
        self.base = profile(self.root / "base.json", "baseline")
        self.version = activate(self.registry, self.base)

    def get_samples(self, target):
        with (target / "samples.csv").open() as file:
            return [{key: value for key, value in row.items() if key != "processing_us"}
                    for row in csv.DictReader(file)]

    def test_legacy_policy_and_scalar_scores_match_batch(self):
        numbers = np.random.default_rng(4).normal(size=400).astype(np.float32)
        numbers[47:68] = np.nan
        scale = Scale.fit(numbers[:40])
        legacy = scores(numbers, scale, Forecaster().eval())["rolling_median"]
        np.testing.assert_array_equal(rolling_scores(numbers, scale), legacy)
        state = ChannelState()
        replayed = [state.score(None if np.isnan(x) else scale.sample(float(x))) for x in numbers]
        replayed = np.asarray([np.nan if x is None else x for x in replayed], dtype=np.float32)
        np.testing.assert_array_equal(replayed, legacy)
        np.testing.assert_array_equal(apply_rule(replayed, Rule(1.4, 2, 1)),
                                      confirmed_alarms(legacy, 1.4))

    def test_release_and_missing_sample_are_causal(self):
        rule = Rule(1., 2, 3)
        readings = [2., 2., .5, 2., .5, .5, .5, 2., 2., None]
        state = Alarm()
        self.assertEqual([state.step(value, i, rule) for i, value in enumerate(readings)],
                         [False, True, True, True, True, True, False, False, True, False])

    def test_restart_retry_and_bad_inputs(self):
        observations = [row(i, 0 if i < 5 else 10) for i in range(8)]
        first = write_rows(self.root / "first.csv", observations)
        second = write_rows(self.root / "second.csv", [
            row(7, 10), row(7, 11), row(10, ""), row(9, 0), row(11, 0, unit="volts"),
            row(11, "nan"), row(11, 0, channel="unknown"), ("invalid", "a", "normalized", 0),
            row(12, 0), row(13, 2),
        ])
        replay(self.registry, first)
        result = replay(self.registry, second)
        self.assertEqual(result["accepted"], 3)
        self.assertEqual(result["rejected"], {"duplicate": 1, "conflicting_duplicate": 1, "late_sample": 1,
                                             "wrong_unit": 1, "invalid_value": 1, "unknown_channel": 1,
                                             "invalid_timestamp": 1})
        report = snapshot(self.registry, self.root / "resumed", recent_slots=5)
        self.assertEqual(report["channels"]["a"]["implicit_missing_slots"], 3)
        self.assertEqual(report["recent_channels"]["a"]["span_slots"], 5)
        with (self.root / "resumed/alerts.csv").open() as file:
            alerts = list(csv.DictReader(file))
        self.assertEqual([(r["start_slot"], r["end_slot"], r["reason"]) for r in alerts],
                         [("6", "8", "observation_gap"), ("13", "", "")])
        comparison = self.root / "one-pass"
        activate(comparison, self.base)
        joined = write_rows(self.root / "all.csv", observations + [
            row(7, 10), row(7, 11), row(10, ""), row(9, 0), row(11, 0, unit="volts"),
            row(11, "nan"), row(11, 0, channel="unknown"), ("invalid", "a", "normalized", 0),
            row(12, 0), row(13, 2),
        ])
        replay(comparison, joined)
        snapshot(comparison, self.root / "single")
        self.assertEqual(self.get_samples(self.root / "resumed"), self.get_samples(self.root / "single"))

    def test_release_rollback_uses_original_checkpoint(self):
        replay(self.registry, write_rows(self.root / "first.csv", [row(i, 0) for i in range(5)]))
        next_release = activate(self.registry, profile(self.root / "candidate.json", "candidate", 2.))
        self.assertNotEqual(next_release, self.version)
        replay(self.registry, write_rows(self.root / "candidate.csv", [row(15, 0)]))
        self.assertEqual(activate(self.registry), self.version)
        self.assertEqual(active(self.registry).digest, self.version)
        replay(self.registry, write_rows(self.root / "continue.csv", [row(5, 10), row(6, 10)]))
        stats = snapshot(self.registry, self.root / "rollback")
        self.assertEqual(stats["channels"]["a"]["accepted_rows"], 7)
        self.assertEqual(stats["channels"]["a"]["alert_events"], 1)

    def test_audit_counts_only_reviewed_windows_and_checks_coverage(self):
        source = write_rows(self.root / "audit-input.csv", [row(i, 0 if i < 5 else 10) for i in range(8)])
        replay(self.registry, source)
        snapshot_dir = self.root / "audit-snapshot"
        snapshot(self.registry, snapshot_dir)
        reviews = self.root / "reviews.csv"
        with reviews.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["channel", "start_slot", "end_slot", "events", "mode"])
            writer.writerow(["a", 0, 8, "[[5, 8]]", "reviewed_fixture"])
        report = audit(snapshot_dir, reviews, {"event_recall": .9, "coverage": .8})
        self.assertEqual(report["summary"]["matched_events"], 1)
        self.assertEqual(report["summary"]["median_delay_samples"], 1)
        self.assertEqual(report["summary"]["coverage"], .5)
        self.assertFalse(report["all_configured_checks_met"])
        self.assertNotIn("false_events_per_scored_hour", report["summary"])

    def test_failed_batch_leaves_no_partial_samples_or_checkpoint(self):
        incoming = write_rows(self.root / "incoming.csv", [row(0, 0), row(1, 0)])
        original = ChannelState.score

        def failing(state, value):
            if state.history:
                raise RuntimeError("interrupt replay")
            return original(state, value)

        with patch.object(ChannelState, "score", failing), self.assertRaises(RuntimeError):
            replay(self.registry, incoming)
        stats = snapshot(self.registry, self.root / "interrupted")
        self.assertEqual(stats["channels"], {})
        self.assertEqual(replay(self.registry, incoming)["accepted"], 2)


if __name__ == "__main__":
    unittest.main()
