"""Run a repeatable historical replay with restarts, invalid rows and rollback."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from math import ceil
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np

from alert_policy import apply_rule, rolling_scores
from data import load_nasa
from shadow import FIELDS, load_profile


def batches(data, profile, count):
    channels = sorted(data, key=lambda c: c.key)
    selected = [next(c for c in channels if c.key == "E-13")]
    for mission in ("MSL", "SMAP"):
        selected.append(next(c for c in channels if c.mission == mission and c not in selected))
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)

    def row(c, index, value, unit="normalized"):
        return ((epoch + timedelta(seconds=index)).isoformat(), c.key, unit, value)

    def records():
        for i in range(count):
            for position, c in enumerate(selected):
                if i >= len(c.test) or (position == 0 and 150 <= i <= 155):
                    continue
                value = float(c.test[i])
                if position == 2 and count - 1024 <= i:
                    value += 8 * profile["channels"][c.key]["spread"]
                if position == 1 and i == 510:
                    value = ""
                yield row(c, i, value)
            high = selected[0]
            if i == 160:
                stale = float(high.test[152])
                yield row(high, 152, stale)
                yield row(high, 159, float(high.test[159]))
                yield row(high, 159, float(high.test[159]) + 1.)
                yield row(high, i, stale, unit="unexpected")
                yield ("bad timestamp", high.key, "normalized", stale)
                yield ("2000-01-01T00:03:00.500Z", high.key, "normalized", stale)

    rows = list(records())
    return rows, [c.key for c in selected]


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)


def command(registry, action, *paths):
    source = Path(__file__).with_name("shadow.py")
    args = [sys.executable, str(source), "--registry", str(registry), action, *map(str, paths)]
    return subprocess.check_output(args, text=True).strip()


def fingerprint(registry, version):
    digest = hashlib.sha256()
    with sqlite3.connect(registry / f"{version}.sqlite") as connection:
        for query in ("SELECT channel,slot,timestamp,value,score,outside_reference,alert,quality "
                      "FROM samples ORDER BY channel,slot",
                      "SELECT * FROM alerts ORDER BY channel,start_slot",
                      "SELECT * FROM state ORDER BY channel"):
            for row in connection.execute(query):
                digest.update((json.dumps(row) + "\n").encode())
    return digest.hexdigest()


def verify_batch_scores(registry, version):
    release = load_profile(registry, version)
    with sqlite3.connect(registry / f"{version}.sqlite") as db:
        for channel in sorted(release.streams):
            rows = db.execute("SELECT slot,value,score,alert FROM samples WHERE channel=? ORDER BY slot",
                              (channel,)).fetchall()
            if not rows:
                continue
            indices = np.array([row[0] for row in rows]) - rows[0][0]
            series = np.full(int(indices[-1]) + 1, np.nan, dtype=np.float32)
            series[indices] = [row[1] if row[1] is not None else np.nan for row in rows]
            stream = release.streams[channel]
            expected = rolling_scores(series, stream.scale)
            actual = np.array([row[2] if row[2] is not None else np.nan for row in rows])
            np.testing.assert_allclose(actual, expected[indices], rtol=2e-7, atol=1e-7, equal_nan=True)
            np.testing.assert_array_equal([row[3] for row in rows], apply_rule(expected, stream.rule)[indices])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--profiles", type=Path, default=Path("runs/policy-validation"))
    parser.add_argument("--out", type=Path, default=Path("runs/shadow-demo"))
    parser.add_argument("--samples", type=int, default=5000)
    args = parser.parse_args()
    if args.samples < 1500:
        parser.error("Use at least 1,500 samples so the scripted tests are present.")
    args.out.mkdir(parents=True, exist_ok=False)
    old, new = args.profiles / "baseline.json", args.profiles / "selected.json"
    rows, channels = batches(load_nasa(args.data), json.loads(new.read_text()), args.samples)
    complete, first, second = [args.out / (part + ".csv") for part in ("input", "part-1", "part-2")]
    save_csv(complete, rows)
    pivot = len(rows) // 2
    save_csv(first, rows[:pivot])
    save_csv(second, rows[pivot:])

    resumed = args.out / "resumed"
    old_id = command(resumed, "activate", old)
    json.loads(command(resumed, "replay", first))
    selected_id = command(resumed, "activate", new)
    phase_one = json.loads(command(resumed, "replay", first))
    phase_two = json.loads(command(resumed, "replay", second))
    before_retry = fingerprint(resumed, selected_id)
    retry = json.loads(command(resumed, "replay", first))
    assert retry["accepted"] == 0 and fingerprint(resumed, selected_id) == before_retry
    selected_report = args.out / "selected-snapshot"
    command(resumed, "snapshot", selected_report)

    monolithic = args.out / "one-pass"
    assert command(monolithic, "activate", new) == selected_id
    single_run = json.loads(command(monolithic, "replay", complete))
    assert fingerprint(monolithic, selected_id) == before_retry
    verify_batch_scores(monolithic, selected_id)

    batched = args.out / "batch-profile"
    command(batched, "activate", new)
    batch_size = 512
    current = args.out / "profile-batch.csv"
    durations = []
    rss = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        save_csv(current, batch)
        timings = json.loads(command(batched, "replay", current))
        if len(batch) == batch_size:
            durations.append(timings["wall_seconds"])
        rss.append(timings["peak_rss_mib"])
    assert fingerprint(batched, selected_id) == before_retry
    durations.sort()
    chunk_profile = {"rows_per_full_batch": batch_size, "full_batches_timed": len(durations),
                     "p95_full_batch_wall_ms_including_commit": round(1000 * durations[ceil(.95 * len(durations)) - 1], 3),
                     "peak_replay_process_rss_mib": max(rss), "matches_one_pass": True}

    assert command(resumed, "rollback") == old_id
    rollback = json.loads(command(resumed, "replay", second))
    assert rollback["accepted"] == phase_two["accepted"]
    command(resumed, "snapshot", args.out / "rollback-snapshot")
    baseline_reference = args.out / "baseline-reference"
    command(baseline_reference, "activate", old)
    command(baseline_reference, "replay", complete)
    assert fingerprint(resumed, old_id) == fingerprint(baseline_reference, old_id)
    assert fingerprint(resumed, selected_id) == before_retry

    monitor = json.loads((selected_report / "monitor.json").read_text())
    assert "reference_range_drift" in monitor["recent_channels"][channels[-1]]["flags"]
    assert not {"late_sample", "duplicate", "conflicting_duplicate", "wrong_unit", "off_cadence",
                "invalid_timestamp"} - monitor["input_rejections"].keys()
    report = {"data": "Historical NASA traces with a synthetic clock, gaps, bad inputs, retry, and a level shift",
              "channels": channels, "input_rows": len(rows),
              "restart_matches_one_pass": True, "matches_batch_scores_and_alarms": True,
              "retry_preserves_scoring_state": True,
              "rollback_matches_old_policy_one_pass": True, "selected_release": load_profile(resumed, selected_id).digest,
              "baseline_release": old_id, "selected_replay_chunks": [phase_one, phase_two],
              "one_pass": single_run, "batched_profile": chunk_profile, "retry": retry, "rollback_resume": rollback,
              "monitor": monitor}
    report["one_pass"]["accepted_rows_per_second"] = round(
        single_run["accepted"] / single_run["wall_seconds"], 1
    )
    (args.out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Restart, retry, malformed data, drift and rollback verified on {single_run['accepted']:,} readings.")
    print(f"One-pass: {single_run['wall_seconds']:.3f} seconds, {single_run['peak_rss_mib']:.1f} MiB peak RSS.")


if __name__ == "__main__":
    main()
