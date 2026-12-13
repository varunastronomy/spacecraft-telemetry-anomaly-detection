"""Benchmark causal anomaly detection on independent ESA and NASA releases."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import zlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import torch

from data import FILES, load_nasa, load_opssat, sha256
from metrics import (classification, confirmed_alarms, event_counts, percentile,
                     ratio, segment_score)
from models import METHODS, WINDOW, Scale, erase_bursts, scores, train_model

ESA_LIMIT = .95
NASA_LIMIT = .995
CONDITIONS = ("clean", "missing_bursts")


def stable_seed(key, seed):
    return zlib.crc32(key.encode(), seed)


def stressed(values, condition, key, seed):
    return values if condition == "clean" else erase_bursts(values, stable_seed(key, seed))


def thresholds(calibration, quantile, minimum=1):
    result = {}
    for method in METHODS:
        pooled = [score for values in calibration.values() for score in values[method]]
        fallback = percentile(pooled, quantile)
        if fallback is None:
            raise ValueError(f"No usable calibration scores for {method}.")
        for channel, values in calibration.items():
            local = np.asarray(values[method])
            learned = percentile(local, quantile) if np.isfinite(local).sum() >= minimum else None
            result.setdefault(channel, {})[method] = max(learned if learned is not None else fallback, 1e-6)
    result["fallback"] = {
        method: max(percentile([score for group in calibration.values() for score in group[method]],
                              quantile), 1e-6)
        for method in METHODS
    }
    return result


def save_bundle(output, name, model, scales, limits, granularity):
    torch.save(model.state_dict(), output / f"{name}.pt")
    (output / f"{name}.json").write_text(json.dumps({
        "name": name, "granularity": granularity, "window": WINDOW,
        "scales": {key: asdict(value) for key, value in scales.items()}, "thresholds": limits,
        "scores_are_probabilities": False
    }, indent=2) + "\n")


def esa_official(rows):
    by_channel = defaultdict(list)
    for row in rows:
        if row.official_train:
            by_channel[row.channel].append(row)
    train, calibration = [], []
    for series in by_channel.values():
        ordered = sorted(series, key=lambda r: (r.start, r.key))
        cut = int(.80 * len(ordered))
        train.extend(ordered[:cut])
        calibration.extend(ordered[cut:])
    return train, calibration, [row for row in rows if not row.official_train], 0


def esa_chronological(rows):
    ordered = sorted(row.start for row in rows)
    first, second = [ordered[int(fraction * len(ordered))] for fraction in (.60, .80)]
    train = [row for row in rows if row.end < first]
    calibration = [row for row in rows if row.start >= first and row.end < second]
    test = [row for row in rows if row.start >= second]
    return train, calibration, test, len(rows) - len(train) - len(calibration) - len(test)


def run_esa(name, split, output, args):
    train, calibration, test, straddled = split
    nominal = defaultdict(list)
    for row in train:
        if not row.anomaly:
            nominal[row.channel].append(row.values)
    scales = {channel: Scale.fit(np.concatenate(values)) for channel, values in nominal.items()}
    model, fit = train_model([(scales[channel].apply(values), 64) for channel, segments in nominal.items()
                              for values in segments], args.seed, args.epochs, args.max_windows)
    limit_data = {channel: {method: [] for method in METHODS} for channel in scales}
    for row in calibration:
        if not row.anomaly and row.channel in scales:
            result = scores(row.values, scales[row.channel], model)
            for method in METHODS:
                limit_data[row.channel][method].append(segment_score(result[method]))
    limits = thresholds(limit_data, ESA_LIMIT, minimum=18)
    save_bundle(output, name, model, scales, limits, "segment")
    rows = []
    for condition in CONDITIONS:
        for row in test:
            values = stressed(row.values, condition, f"esa:{row.key}", args.seed)
            result = scores(values, scales[row.channel], model) if row.channel in scales else {}
            for method in METHODS:
                threshold = limits.get(row.channel, limits["fallback"])[method]
                score = segment_score(result[method]) if method in result else np.nan
                rows.append({
                    "condition": condition, "method": method, "segment": row.key, "channel": row.channel,
                    "started": str(row.start), "samples": len(values), "available": int(np.isfinite(values).sum()),
                    "anomaly": row.anomaly, "score": score, "threshold": threshold,
                    "alert": bool(np.isfinite(score) and score > threshold)
                })
    raw = pd.DataFrame(rows)
    raw.to_csv(output / f"{name}-segments.csv", index=False)
    report = {}
    for (condition, method), group in raw.groupby(["condition", "method"]):
        results = classification(group.anomaly.to_numpy(), group.alert.to_numpy(),
                                 (group.score / group.threshold).to_numpy())
        results["input_availability"] = ratio(int(group.available.sum()), int(group.samples.sum()))
        report.setdefault(condition, {})[method] = results
    training_set, calibration_set, testing_set = [[x.key for x in part] for part in (train, calibration, test)]
    def stats(part):
        return {"segments": len(part), "anomalous": sum(row.anomaly for row in part),
                "first_time": str(min(row.start for row in part)),
                "last_time": str(max(row.end for row in part))}
    split_info = {"fit": stats(train), "calibration": stats(calibration), "test": stats(test),
                  "excluded_crossing_partition": straddled, "fit_ids": training_set,
                  "calibration_ids": calibration_set, "test_ids": testing_set}
    result = {"metrics": report, "training": fit, "split": split_info}
    print(f"{name} · {len(test)} test segments · {sum(row.anomaly for row in test)} anomalies", flush=True)
    return result


def event_row(channel, condition, method, estimates, threshold):
    flags = confirmed_alarms(estimates, threshold)
    truth = channel.labels
    true_count, num_alerts, delays = event_counts(truth, flags)
    valid = np.isfinite(estimates)
    return {
        "condition": condition, "method": method, "mission": channel.mission,
        "channel": channel.key, "sample_count": len(truth), "scored_samples": int(valid.sum()),
        "truth_events": true_count, "alerts": num_alerts, "matched": len(delays),
        "event_false_alerts": num_alerts - len(delays), "missed_events": true_count - len(delays),
        "false_alert_samples": int((flags & ~truth).sum()), "flagged_samples": int(flags.sum()),
        "threshold": threshold, "detection_delays": delays,
    }, flags


def summarize_events(rows, ranked, available):
    events = sum(row["truth_events"] for row in rows)
    alerts = sum(row["alerts"] for row in rows)
    matched = sum(row["matched"] for row in rows)
    samples = sum(row["sample_count"] for row in rows)
    scored = sum(row["scored_samples"] for row in rows)
    delays = [delay for row in rows for delay in row["detection_delays"]]
    truth = np.concatenate([entry[0] for entry in ranked])
    score = np.concatenate([entry[1] for entry in ranked])
    return {
        "channels": len(rows), "samples": samples, "scored_samples": scored,
        "input_availability": ratio(available, samples), "coverage": ratio(scored, samples),
        "true_events": events, "predicted_events": alerts, "matched_events": matched,
        "false_alerts": alerts - matched, "missed_events": events - matched,
        "event_precision": ratio(matched, alerts), "event_recall": ratio(matched, events),
        "event_f1": ratio(2 * matched, events + alerts),
        "false_events_per_1000_scored_samples": 1000 * ratio(alerts - matched, scored),
        "false_alert_samples_per_1000_scored_samples": 1000 * ratio(
            sum(row["false_alert_samples"] for row in rows), scored
        ),
        "median_detection_delay_samples": float(np.median(delays)) if delays else None,
        "unadjusted_sample_average_precision": float(average_precision_score(truth, score)),
    }


def run_nasa(channels, output, args):
    cut = {channel.key: int(.75 * len(channel.train)) for channel in channels}
    scales = {channel.key: Scale.fit(channel.train[:cut[channel.key]]) for channel in channels}
    model, fit = train_model([(scales[c.key].apply(c.train[:cut[c.key]]), 2000) for c in channels],
                             args.seed, args.epochs, args.max_windows)
    calibration = {c.key: scores(c.train[cut[c.key]:], scales[c.key], model) for c in channels}
    limits = thresholds(calibration, NASA_LIMIT, minimum=128)
    save_bundle(output, "nasa", model, scales, limits, "sample")
    rows, ranked = defaultdict(list), defaultdict(list)
    availability = defaultdict(int)
    sample, chosen = None, None
    for condition in CONDITIONS:
        for channel in channels:
            values = stressed(channel.test, condition, f"nasa:{channel.key}", args.seed)
            result = scores(values, scales[channel.key], model)
            observed = int(np.isfinite(values).sum())
            for method in METHODS:
                threshold = limits[channel.key][method]
                row, flags = event_row(channel, condition, method, result[method], threshold)
                key = condition, method
                rows[key].append(row)
                ranked[key].append((channel.labels, np.where(np.isfinite(result[method]),
                                                             result[method] / threshold, -1)))
                availability[key, channel.mission] += observed
                # Use a documented illustrative trace with a match and a false alert.
                if condition == "clean" and method == METHODS[-1] and row["matched"] and row["event_false_alerts"]:
                    quality = (row["missed_events"] > 0, len(channel.test))
                    if chosen is None or quality > chosen:
                        chosen = quality
                        first_threshold = limits[channel.key][METHODS[0]]
                        sample = (channel, result[METHODS[0]] / first_threshold,
                                  result[method] / threshold, flags)
    pd.DataFrame([row for group in rows.values() for row in group]).to_csv(output / "nasa-channels.csv",
                                                                         index=False)
    report = {}
    for (condition, method), group in rows.items():
        paired = ranked[condition, method]
        scopes = {}
        for mission in ("pooled", "SMAP", "MSL"):
            mask = [mission == "pooled" or row["mission"] == mission for row in group]
            available = sum(availability[(condition, method), key] for key in ("SMAP", "MSL")) \
                if mission == "pooled" else availability[(condition, method), mission]
            scopes[mission] = summarize_events([row for row, keep in zip(group, mask) if keep],
                                                [row for row, keep in zip(paired, mask) if keep], available)
        report.setdefault(condition, {})[method] = scopes
    if sample:
        c, baseline, cnn, flags = sample
        pd.DataFrame({"sample": np.arange(len(c.test)), "value": c.test, "reference": c.labels,
                      "rolling_median_ratio": baseline, "temporal_cnn_ratio": cnn,
                      "temporal_cnn_alert": flags}).to_csv(output / "nasa-example-trace.csv", index=False)
        (output / "nasa-example.json").write_text(json.dumps(
            {"mission": c.mission, "channel": c.key,
             "selection": "Longest illustrative trace with a CNN match and false alert, preferring a trace with a miss."},
            indent=2) + "\n")
    split = {c.key: {"mission": c.mission, "fit_samples": cut[c.key],
                     "calibration_samples": len(c.train) - cut[c.key], "test_samples": len(c.test)}
             for c in channels}
    print(f"NASA · {len(channels)} unique channels · {sum(len(c.test) for c in channels):,} test samples",
          flush=True)
    return {"metrics": report, "training": fit, "split": split}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-windows", type=int, default=70000)
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.max_windows) < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive limits and a seed from 0 to 2³²−1.")
    torch.set_num_threads(args.threads)
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    start = time.perf_counter()
    hashes = {name: sha256(args.data / name) for name in FILES}
    if any(hashes[name] != info[1] for name, info in FILES.items()):
        raise ValueError("Unexpected input release. Run data.py to verify the benchmark data.")
    esa = load_opssat(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".benchmark-", dir=args.out.parent) as temp:
        staged = Path(temp) / "results"
        staged.mkdir()
        report = {
            "protocol": {"seed": args.seed, "threads": args.threads, "epochs": args.epochs,
                         "max_fit_windows": args.max_windows, "esa_score_quantile": ESA_LIMIT,
                         "nasa_score_quantile": NASA_LIMIT, "data_sha256": hashes, "device": "cpu"},
            "esa_official": run_esa("esa_official", esa_official(esa), staged, args),
            "esa_chronological": run_esa("esa_chronological", esa_chronological(esa), staged, args),
            "nasa": run_nasa(load_nasa(args.data), staged, args)
        }
        report["protocol"]["runtime_seconds"] = round(time.perf_counter() - start, 2)
        (staged / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(args.out)
    for scope in ("esa_official", "esa_chronological", "nasa"):
        for method in METHODS:
            values = report[scope]["metrics"]["clean"][method]
            value = values["pooled"]["event_f1"] if scope == "nasa" else values["f1"]
            print(f"{scope:20} {method:16} clean F1 {value:.3f}")
    print(f"Results at {args.out}")


if __name__ == "__main__":
    main()
