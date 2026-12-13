"""Restartable, versioned CSV shadow replay for the rolling telemetry detector."""
import argparse
from collections import Counter
from contextlib import closing
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import sqlite3
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter, perf_counter_ns

from alert_policy import Alarm, ChannelState, Rule
from telemetry import Scale, f32, ratio

FIELDS = ("timestamp", "channel", "unit", "value")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
SCHEMA = """
CREATE TABLE IF NOT EXISTS identity (id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS state (
  channel TEXT PRIMARY KEY, slot INTEGER NOT NULL, history TEXT NOT NULL, alarm TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS samples (
  channel TEXT NOT NULL, slot INTEGER NOT NULL, timestamp TEXT NOT NULL, value REAL, score REAL,
  outside_reference INTEGER NOT NULL, alert INTEGER NOT NULL, quality TEXT NOT NULL,
  processing_us REAL NOT NULL, PRIMARY KEY (channel, slot)
);
CREATE TABLE IF NOT EXISTS alerts (
  channel TEXT NOT NULL, start_slot INTEGER NOT NULL, end_slot INTEGER, reason TEXT,
  PRIMARY KEY (channel, start_slot)
);
CREATE TABLE IF NOT EXISTS rejected (
  reason TEXT PRIMARY KEY, count INTEGER NOT NULL
);
"""


@dataclass(frozen=True)
class Stream:
    unit: str
    cadence_us: int
    jitter_us: int
    scale: Scale
    low: float
    high: float
    rule: Rule


@dataclass(frozen=True)
class Release:
    digest: str
    name: str
    timebase: str
    epoch_us: int
    streams: dict[str, Stream]
    monitor: dict[str, float | int]


def utc_microseconds(text):
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("Timestamps must include a UTC offset.")
    elapsed = value - EPOCH
    return (elapsed.days * 86400 + elapsed.seconds) * 1_000_000 + elapsed.microseconds


def load_release(payload):
    raw = json.loads(payload)
    if not isinstance(raw, dict) or not isinstance(raw.get("channels"), dict) or not isinstance(raw.get("monitor"), dict):
        raise ValueError("A release must supply channel and monitor objects.")
    if (raw["schema"] != 1 or raw["timebase"] not in ("synthetic_sample_clock", "utc")
            or not isinstance(raw["name"], str) or not raw["name"].strip()):
        raise ValueError("Unsupported or unnamed release.")
    monitors = raw["monitor"]
    limits = [monitors[name] for name in ("min_coverage", "max_outside_reference")]
    alert_budget = monitors["alert_events_per_1000"]
    minimum = monitors["min_scored_samples"]
    if (not all(isfinite(value) and 0 <= value <= 1 for value in limits) or not isfinite(alert_budget)
            or alert_budget <= 0 or type(minimum) is not int or minimum < 1):
        raise ValueError("Invalid monitoring thresholds.")
    streams = {}
    for channel, row in raw["channels"].items():
        cadence, jitter = row["cadence_ms"], row["jitter_ms"]
        scale = Scale(row["center"], row["spread"])
        low, high = row["reference"]["low"], row["reference"]["high"]
        if (not channel.strip() or not isinstance(row["unit"], str) or not row["unit"].strip()
                or type(cadence) is not int or cadence < 1 or type(jitter) is not int
                or not 0 <= 2 * jitter < cadence or not isfinite(scale.center) or not isfinite(scale.spread)
                or not isfinite(f32(scale.center)) or not isfinite(f32(scale.spread))
                or f32(scale.spread) <= 0 or not isfinite(low) or not isfinite(high) or high < low):
            raise ValueError(f"Invalid channel contract: {channel}")
        streams[channel] = Stream(row["unit"], cadence * 1000, jitter * 1000, scale, low, high,
                                  Rule(**row["rule"]))
    if not streams:
        raise ValueError("A release needs at least one channel.")
    return Release(hashlib.sha256(payload).hexdigest(), raw["name"], raw["timebase"],
                   utc_microseconds(raw["epoch"]), streams, monitors)


def replace_file(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def activate(registry, profile=None):
    """Activate a verified release, or switch back to the previous one."""
    registry.mkdir(parents=True, exist_ok=True)
    pointer = registry / "active.json"
    profiles = registry / "profiles"
    profiles.mkdir(exist_ok=True)
    with (registry / ".release-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prior = json.loads(pointer.read_text()) if pointer.exists() else {}
        old = prior.get("active")
        if profile is None:
            version = prior.get("previous")
            if not version:
                raise ValueError("No prior release is available for rollback.")
            load_profile(registry, version)
        else:
            payload = profile.read_bytes()
            version = load_release(payload).digest
            existing = profiles / f"{version}.json"
            if not existing.exists():
                replace_file(existing, payload)
            else:
                load_profile(registry, version)
        if version != old:
            replace_file(pointer, (json.dumps({"active": version, "previous": old}) + "\n").encode())
        return version


def load_profile(registry, digest):
    if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        raise ValueError("Invalid release identifier.")
    release = load_release((registry / "profiles" / f"{digest}.json").read_bytes())
    if release.digest != digest:
        raise ValueError("Saved profile failed its integrity check.")
    return release


def active(registry):
    return load_profile(registry, json.loads((registry / "active.json").read_text())["active"])


def connect(registry, release):
    connection = sqlite3.connect(registry / f"{release.digest}.sqlite", timeout=30)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.executescript(SCHEMA)
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            saved = connection.execute("SELECT id FROM identity").fetchall()
            if saved and saved != [(release.digest,)]:
                raise ValueError("Journal and release identifiers differ.")
            connection.execute("INSERT OR IGNORE INTO identity VALUES (?)", (release.digest,))
        return connection
    except Exception:
        connection.close()
        raise


def parse_record(row, release):
    if None in row or any(row.get(k) is None for k in FIELDS):
        raise ValueError("malformed_row")
    channel = row["channel"]
    stream = release.streams.get(channel)
    if stream is None:
        raise ValueError("unknown_channel")
    if row["unit"] != stream.unit:
        raise ValueError("wrong_unit")
    try:
        offset = utc_microseconds(row["timestamp"]) - release.epoch_us
    except (ValueError, OverflowError):
        raise ValueError("invalid_timestamp") from None
    if offset < 0:
        raise ValueError("before_epoch")
    slot, remainder = divmod(offset, stream.cadence_us)
    if remainder > stream.jitter_us:
        if stream.cadence_us - remainder > stream.jitter_us:
            raise ValueError("off_cadence")
        slot += 1
    try:
        value = float(row["value"]) if row["value"].strip() else None
    except ValueError:
        raise ValueError("invalid_value") from None
    if value is not None and not isfinite(value):
        raise ValueError("invalid_value")
    return channel, slot, value


def close_alert(connection, channel, opened, slot, reason):
    connection.execute("UPDATE alerts SET end_slot=?, reason=? WHERE channel=? AND start_slot=?",
                       (slot, reason, channel, opened))


def peak_rss_mib():
    """Prefer the current executable's high-water mark when procfs is available."""
    try:
        with Path("/proc/self/status").open() as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024, 3)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3)


def replay(registry, input_file):
    """Commit a replay batch and its checkpoints together."""
    release = active(registry)
    start = perf_counter()
    rejected = Counter()
    touched = set()
    accepted = 0
    with input_file.open(newline="") as file, closing(connect(registry, release)) as connection:
        rows = csv.DictReader(file)
        if rows.fieldnames is None or not set(FIELDS) <= set(rows.fieldnames):
            raise ValueError("CSV columns must include timestamp, channel, unit, and value.")
        if len(rows.fieldnames) != len(set(rows.fieldnames)):
            raise ValueError("CSV cannot contain repeated column names.")
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            states = {channel: (slot, ChannelState(json.loads(history), Alarm(**json.loads(alarm))))
                      for channel, slot, history, alarm in
                      connection.execute("SELECT channel, slot, history, alarm FROM state")}
            for row in rows:
                sample_start = perf_counter_ns()
                try:
                    channel, slot, value = parse_record(row, release)
                except ValueError as error:
                    rejected[str(error)] += 1
                    continue
                last, state = states.get(channel, (None, None))
                if last is not None and slot <= last:
                    stored = connection.execute("SELECT value FROM samples WHERE channel=? AND slot=?",
                                                (channel, slot)).fetchone()
                    if stored is None:
                        rejected["late_sample"] += 1
                    else:
                        rejected["duplicate" if value == stored[0] else "conflicting_duplicate"] += 1
                    continue
                previous = state.alarm.opened if state else None
                if state is None:
                    state = ChannelState()
                elif slot > last + 1:
                    if previous is not None:
                        close_alert(connection, channel, previous, last + 1, "observation_gap")
                    state.gap(slot - last - 1)
                    previous = None
                stream = release.streams[channel]
                normalized = None if value is None else stream.scale.sample(value)
                score = state.score(normalized)
                outside = normalized is not None and not stream.low <= normalized <= stream.high
                alarm = state.alarm.step(score, slot, stream.rule)
                if previous is None and alarm:
                    connection.execute("INSERT INTO alerts(channel, start_slot) VALUES (?, ?)", (channel, slot))
                elif previous is not None and not alarm:
                    reason = "missing_reading" if score is None else "released"
                    close_alert(connection, channel, previous, slot, reason)
                quality = "missing_value" if value is None else "insufficient_history" if score is None else "scored"
                processing_us = (perf_counter_ns() - sample_start) / 1000
                connection.execute("INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                   (channel, slot, row["timestamp"], value, score, int(outside), int(alarm),
                                    quality, processing_us))
                states[channel] = (slot, state)
                touched.add(channel)
                accepted += 1
            for channel in touched:
                slot, state = states[channel]
                connection.execute("INSERT OR REPLACE INTO state VALUES (?, ?, ?, ?)",
                                   (channel, slot, json.dumps(state.history), json.dumps(asdict(state.alarm))))
            for reason, count in rejected.items():
                connection.execute("""INSERT INTO rejected VALUES (?, ?)
                                      ON CONFLICT(reason) DO UPDATE SET count=count+excluded.count""", (reason, count))
    return {"release": release.digest, "name": release.name, "accepted": accepted,
            "rejected": dict(rejected), "wall_seconds": round(perf_counter() - start, 6),
            "peak_rss_mib": peak_rss_mib()}


def channel_summary(connection, release, recent_slots=None):
    bounds = """WITH bounds AS (
        SELECT channel, MAX(MIN(slot), MAX(slot) - ? + 1) AS first FROM samples GROUP BY channel
    )"""
    args = (recent_slots or 2**62,)
    alerts = dict(connection.execute(bounds + """
        SELECT alerts.channel, COUNT(*) FROM alerts JOIN bounds USING(channel)
        WHERE start_slot >= bounds.first GROUP BY alerts.channel""", args))
    thresholds, channels = release.monitor, {}
    grouped = connection.execute(bounds + """
        SELECT samples.channel, bounds.first, MAX(slot), COUNT(*), COUNT(value),
               COUNT(score), SUM(outside_reference), SUM(alert)
        FROM samples JOIN bounds USING(channel) WHERE slot >= bounds.first GROUP BY samples.channel""", args)
    for channel, first, last, rows, observed, scored, outside, flagged in grouped:
        slots = last - first + 1
        count = alerts.get(channel, 0)
        coverage = ratio(scored, slots)
        out_of_reference = ratio(outside, observed)
        rate = 1000 * ratio(count, scored)
        status = []
        if scored < thresholds["min_scored_samples"]:
            status.append("insufficient_monitoring_history")
        else:
            if coverage < thresholds["min_coverage"]:
                status.append("low_coverage")
            if out_of_reference > thresholds["max_outside_reference"]:
                status.append("reference_range_drift")
            if rate > thresholds["alert_events_per_1000"]:
                status.append("alert_rate_exceeded")
        channels[channel] = {
            "span_slots": slots, "accepted_rows": rows, "observed": observed, "scored": scored,
            "implicit_missing_slots": slots - rows, "explicit_missing_values": rows - observed,
            "scored_fraction": coverage, "observed_fraction_outside_reference": out_of_reference,
            "alert_events": count, "alerted_slots": flagged, "alert_events_per_1000_scored": rate,
            "flags": status, "latest_slot": last,
            "cadence_ms": release.streams[channel].cadence_us // 1000,
        }
    return {
        "release": release.digest, "name": release.name, "timebase": release.timebase,
        "input_rejections": dict(connection.execute("SELECT reason, count FROM rejected")),
        "channels": channels, "channels_without_data": sorted(set(release.streams) - channels.keys()),
        "monitor_thresholds": thresholds,
    }


def snapshot(registry, output, recent_slots=1024):
    if recent_slots < 1:
        raise ValueError("Recent window must contain at least one slot.")
    release = active(registry)
    if output.exists():
        raise FileExistsError(f"Snapshot already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".snapshot-", dir=output.parent) as temp:
        staged = Path(temp) / "snapshot"
        staged.mkdir()
        with closing(connect(registry, release)) as connection:
            connection.execute("BEGIN")
            report = channel_summary(connection, release)
            report["recent_slots"] = recent_slots
            report["recent_channels"] = channel_summary(connection, release, recent_slots)["channels"]
            count = connection.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
            if count:
                offset = max(0, ceil(.95 * count) - 1)
                p95 = connection.execute("SELECT processing_us FROM samples ORDER BY processing_us LIMIT 1 OFFSET ?",
                                         (offset,)).fetchone()[0]
                report["p95_row_processing_us_excluding_db_insert_and_batch_commit"] = p95
            for name, query in {
                "samples": "SELECT * FROM samples ORDER BY channel, slot",
                "alerts": "SELECT * FROM alerts ORDER BY channel, start_slot",
            }.items():
                cursor = connection.execute(query)
                with (staged / f"{name}.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow([column[0] for column in cursor.description])
                    writer.writerows(cursor)
            (staged / "monitor.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("activate").add_argument("profile", type=Path)
    actions.add_parser("rollback")
    actions.add_parser("replay").add_argument("input", type=Path)
    snapshot_args = actions.add_parser("snapshot")
    snapshot_args.add_argument("output", type=Path)
    snapshot_args.add_argument("--recent-slots", type=int, default=1024)
    args = parser.parse_args()
    try:
        if args.action == "activate":
            print(activate(args.registry, args.profile))
        elif args.action == "rollback":
            print(activate(args.registry))
        elif args.action == "replay":
            print(json.dumps(replay(args.registry, args.input), allow_nan=False))
        else:
            report = snapshot(args.registry, args.output, args.recent_slots)
            print(f"Saved {len(report['channels'])} channel summaries to {args.output}.")
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error, OverflowError) as error:
        parser.exit(2, f"Shadow operation failed: {error}\n")


if __name__ == "__main__":
    main()
