# Telemetry shadow replay

The rolling detector supports chronological replay in a local SQLite journal. Each release pins the normalization, alert rule, expected units and cadence, and monitoring limits. Train and score the original ESA supervised and temporal benchmarks from the [project README](README.md).

## Alert-policy evidence

The upgraded policy targets half of the baseline's event rate on the nominal portion of the validation data. A grid varied the score quantile and confirmation and release lengths. The objective prioritized recall and delay on deliberately injected validation changes under the nominal alert budget. The held-out NASA test was replayed after the rule was fixed. This is a retrospective comparison on the previously reported historical test.

| NASA test condition | Policy | Matched of 104 events | Unmatched alerts | Event F1 | Median delay, samples |
| --- | --- | ---: | ---: | ---: | ---: |
| As released | Baseline | 58 | 438 | 0.193 | 25 |
| As released | Validation-selected | 56 | 375 | 0.209 | 20.5 |
| Added gaps | Baseline | 51 | 509 | 0.154 | 34 |
| Added gaps | Validation-selected | 49 | 457 | 0.161 | 28 |

The selected rule keeps two consecutive exceedances and uses the 99.75th nominal score percentile. Fewer alert events coexist with long flagged intervals. In the archived test, false-alert sample occupancy went from 85.51 to 85.33 samples per 1,000 scored samples, so improved event counts alone do not imply a comparable reduction in review time. Per-mission results and the complete candidate grid are in [policy-validation.json](example/policy-validation.json).

## Reproduce the historical shadow run

```bash
python validate_policy.py --out runs/policy-qualified
python shadow_demo.py --profiles runs/policy-qualified --out runs/shadow-final
python -m unittest -v test_benchmark test_shadow
```

The demo uses public historical NASA values, a synthetic sample clock, and controlled faults. It checks consistency with the batch scorer, equality between restart and single-pass runs, retry deduplication, malformed-record handling, drift flags, and rollback to the previous checkpoint. The [verification report](example/shadow-verification.json) includes local CPU throughput, peak memory, and p95 wall time for full 512-row batches including SQLite commit. Individual sample processing timings exclude insertion and batch commit.

## Replay interface and recovery

CSV input has `timestamp,channel,unit,value` columns. Timestamps carry a UTC offset and map to slots under the release's epoch, cadence, and jitter. Empty values represent missing readings. Keep arrival order. An exact repeat is deduplicated by channel and slot. Conflicting repeats, late readings, unknown channels, invalid values or timestamps, and incompatible units are counted by reason. Gaps close an active event, advance missing history, and may cause the detector to abstain until it has enough context.

```bash
python shadow.py --registry runs/replay-state activate runs/policy-qualified/selected.json
python shadow.py --registry runs/replay-state replay runs/shadow-final/input.csv
python shadow.py --registry runs/replay-state snapshot runs/replay-review --recent-slots 1024
```

A replay transaction includes accepted samples, events, rejection counts, and channel checkpoints. Replaying a completed chunk keeps the same events and state while incrementing duplicate counters. A snapshot exports samples, alert intervals, and cumulative and recent-window quality metrics. Review flagged channels for low coverage, values outside the validation reference range, or excessive alert volume. The registry keeps separate journals for each profile digest. An in-flight replay completes under its pinned profile. After activating a candidate over an earlier release, use `python shadow.py --registry <registry> rollback` to restore the previous profile and its checkpoint. Replay buffered inputs to catch that journal up if needed.

## Qualify a target mission

1. Agree the channel contract with the data owner. Record units, timestamp cadence and allowed jitter, the source clock, operating modes, expected gaps, and a reviewed nominal calibration interval. Build the release profile using those values and retain the dataset, configuration, and model revisions. The supplied NASA profile uses a synthetic clock and normalized readings.
2. Freeze the release and collect an independent, reviewed holdout from the intended mission. Replay batches, disruptions, and restarts on the intended hardware. Time both full-batch commits and the delay between known event onset and the emitted alert.
3. Add a `reviews.csv` of explicitly reviewed chronological windows. Use `channel,start_slot,end_slot,events,mode` columns and JSON pairs such as `[[160,175]]` for half-open reference intervals. Use `[]` for reviewed nominal periods. The auditor scores only reviewed windows and groups results by mode.

```bash
python audit_shadow.py --snapshot runs/replay-review --reviews reviews.csv \\
  --limits operator-limits.json --out runs/target-qualification.json
```

`operator-limits.json` accepts numeric `coverage` and `event_recall` minimums and `false_events_per_1000_scored` and `median_delay_samples` maximums. Omit the file to report metrics without approval criteria. For genuine UTC telemetry the auditor also reports false events per scored hour. Supply limits before opening the final holdout.

4. Review the snapshot with an operator before promoting a release. Record false alerts, missed events, and drift. If data distribution, calibration, sensor cadence, or the policy changes, replay both the reference holdout and a new reviewed window. Use rollback whenever the candidate exceeds the approved limits.

Target acceptance still requires reviewed telemetry, limits, and a hardware budget from the intended mission. The [reviewed NASA audit](example/shadow-reviewed-audit.json) demonstrates the audit interface on an archived trace. [NIST validation and monitoring guidance](https://airc.nist.gov/airmf-resources/playbook/measure/) · [Google production monitoring guidance](https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring)
