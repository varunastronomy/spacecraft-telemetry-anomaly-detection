"""Qualify a shadow snapshot on explicitly reviewed time windows."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from statistics import median

from metrics import match_intervals, ratio


@dataclass(frozen=True)
class Review:
    channel: str
    mode: str
    start: int
    end: int
    events: list[tuple[int, int]]


def read_reviews(path, known_channels):
    rows = defaultdict(list)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            channel, start, end = row["channel"], int(row["start_slot"]), int(row["end_slot"])
            if channel not in known_channels or not 0 <= start < end:
                raise ValueError(f"Invalid review window for {channel}.")
            events = json.loads(row["events"])
            pairs = []
            for a, b in events:
                if type(a) is not int or type(b) is not int or not start <= a < b <= end:
                    raise ValueError(f"An event lies outside its reviewed window for {channel}.")
                pairs.append((a, b))
            pairs.sort()
            if any(end > following for (_, end), (following, _) in zip(pairs, pairs[1:])):
                raise ValueError(f"Overlapping reference events for {channel}.")
            rows[channel].append(Review(channel, row.get("mode") or "unspecified", start, end, pairs))
    if not rows:
        raise ValueError("Supply at least one reviewed window.")
    for channel, windows in rows.items():
        windows.sort(key=lambda review: review.start)
        if any(a.end > b.start for a, b in zip(windows, windows[1:])):
            raise ValueError(f"Overlapping reviewed windows for {channel}.")
    return rows


def read_snapshot(snapshot, latest):
    scored, alerts = defaultdict(list), defaultdict(list)
    with (snapshot / "samples.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["score"]:
                scored[row["channel"]].append(int(row["slot"]))
    with (snapshot / "alerts.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            channel = row["channel"]
            end = int(row["end_slot"]) if row["end_slot"] else latest[channel] + 1
            alerts[channel].append((int(row["start_slot"]), end))
    return scored, alerts


def measure(rows, timebase):
    reviewed = sum(row["reviewed_slots"] for row in rows)
    observed = sum(row["scored"] for row in rows)
    reference = sum(row["reference"] for row in rows)
    alerts = sum(row["alerts"] for row in rows)
    delays = [delay for row in rows for delay in row["delays"]]
    hits = len(delays)
    metrics = {
        "windows": len(rows), "reviewed_slots": reviewed, "scored_slots": observed,
        "coverage": ratio(observed, reviewed), "reference_events": reference,
        "matched_events": hits, "false_alerts": alerts - hits, "missed_events": reference - hits,
        "event_precision": ratio(hits, alerts) if alerts else None,
        "event_recall": ratio(hits, reference) if reference else None,
        "false_events_per_1000_scored": 1000 * ratio(alerts - hits, observed) if observed else None,
        "median_delay_samples": median(delays) if delays else None,
    }
    if timebase == "utc":
        seconds = sum(row["scored"] * row["cadence_ms"] / 1000 for row in rows)
        metrics["false_events_per_scored_hour"] = 3600 * ratio(alerts - hits, seconds) if seconds else None
    return metrics


def audit(snapshot, reviews, limits):
    definitions = {"coverage": (0., 1., "min"), "event_recall": (0., 1., "min"),
                   "false_events_per_1000_scored": (0., float("inf"), "max"),
                   "median_delay_samples": (0., float("inf"), "max")}
    for key, value in limits.items():
        if (key not in definitions or isinstance(value, bool) or not isfinite(value)
                or not definitions[key][0] <= value <= definitions[key][1]):
            raise ValueError(f"Invalid acceptance limit: {key}")
    monitor = json.loads((snapshot / "monitor.json").read_text())
    channels = monitor["channels"]
    windows = read_reviews(reviews, channels.keys() | set(monitor["channels_without_data"]))
    scored, alerts = read_snapshot(snapshot, {key: row["latest_slot"] for key, row in channels.items()})
    results = defaultdict(list)
    for channel, reviewed in windows.items():
        points = scored[channel]
        points.sort()
        for window in reviewed:
            count = bisect_left(points, window.end) - bisect_left(points, window.start)
            clipped = [(max(window.start, start), min(window.end, end)) for start, end in alerts[channel]
                       if start < window.end and end > window.start]
            reference, predicted, delays = match_intervals(window.events, sorted(clipped))
            row = {"reviewed_slots": window.end - window.start, "scored": count, "reference": reference,
                   "alerts": predicted, "delays": delays,
                   "cadence_ms": channels.get(channel, {}).get("cadence_ms", 0)}
            results[window.mode].append(row)
    summary = measure([row for group in results.values() for row in group], monitor["timebase"])
    checks = {}
    for name, limit in limits.items():
        value = summary[name]
        direction = definitions[name][2]
        checks[name] = {"limit": limit, "value": value,
                        "passed": None if value is None else (value >= limit if direction == "min" else value <= limit)}
    return {"release": monitor["release"], "timebase": monitor["timebase"], "summary": summary,
            "by_mode": {mode: measure(rows, monitor["timebase"]) for mode, rows in results.items()},
            "acceptance_checks": checks,
            "all_configured_checks_met": all(c["passed"] is True for c in checks.values()) if checks else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--limits", type=Path, help="JSON object with operator-defined acceptance limits.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        limits = json.loads(args.limits.read_text()) if args.limits else {}
        result = audit(args.snapshot, args.reviews, limits)
        with args.out.open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.exit(2, f"Audit failed: {error}\n")
    print(f"Audited {result['summary']['reviewed_slots']:,} reviewed slots. Report at {args.out}.")


if __name__ == "__main__":
    main()
