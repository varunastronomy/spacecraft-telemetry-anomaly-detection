"""Select a validation-only alert policy and replay the existing NASA holdout."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from alert_policy import Rule, apply_rule, rolling_scores
from benchmark import stable_seed
from data import FILES, load_nasa, sha256
from metrics import event_counts, intervals, percentile, ratio
from models import Scale, erase_bursts

QUANTILES = (.995, .9975, .999)
CONFIRMATION = (2, 3, 4)
RELEASE = (1, 4, 8)
SEED = 2026


def injected_validation(values, scale, key):
    """Add validation-only changes to test response without tuning on test labels."""
    values = values.copy()
    labels = np.zeros(len(values), dtype=bool)
    if len(values) >= 100:
        rng = np.random.default_rng(stable_seed(key, SEED))
        width = min(48, len(values) // 8)
        for i, fraction in enumerate((.25, .50, .75)):
            start = int(fraction * len(values)) + int(rng.integers(-width // 4, width // 4 + 1))
            direction = 1 if i % 2 == 0 else -1
            interval = slice(start, start + width)
            values[interval] += np.float32(direction * (i + 3) * scale.spread)
            labels[interval] = True
    return values, labels


def prepare(channels, bundle):
    validation = {}
    historical = {}
    references = {}
    for channel in channels:
        key = channel.key
        scale = Scale(**bundle["scales"][key])
        start = int(.75 * len(channel.train))
        nominal = channel.train[start:]
        synthetic, truth = injected_validation(nominal, scale, key)
        validation[key] = rolling_scores(nominal, scale), rolling_scores(synthetic, scale), truth
        historical[key] = {
            "mission": channel.mission, "truth": channel.labels,
            "as_released": rolling_scores(channel.test, scale),
            "added_gaps": rolling_scores(erase_bursts(channel.test, stable_seed(f"nasa:{key}", SEED)), scale)
        }
        normalized = scale.apply(nominal)
        references[key] = {"low": percentile(normalized, .01), "high": percentile(normalized, .99)}
    return validation, historical, references


def limits(validation, quantile):
    common = percentile(np.concatenate([row[0] for row in validation.values()]), quantile)
    return {key: max(percentile(row[0], quantile) if np.isfinite(row[0]).sum() >= 128 else common, 1e-6)
            for key, row in validation.items()}


def examine(validation, cutoffs, confirm, release):
    alarms, scored, labeled, detected, flagged = 0, 0, 0, 0, 0
    delays = []
    for key, (normal, injected, truth) in validation.items():
        rule = Rule(cutoffs[key], confirm, release)
        nominal_flags = apply_rule(normal, rule)
        alarms += len(intervals(nominal_flags))
        scored += int(np.isfinite(normal).sum())
        flagged += int(nominal_flags.sum())
        n, _, matches = event_counts(truth, apply_rule(injected, rule))
        labeled += n
        detected += len(matches)
        delays.extend(matches)
    return {"confirmation_samples": confirm, "release_samples": release,
            "nominal_events_per_1000": 1000 * ratio(alarms, scored),
            "nominal_alert_sample_fraction": ratio(flagged, scored),
            "injected_event_recall": ratio(detected, labeled), "injected_events": labeled,
            "median_injected_delay_samples": float(np.median(delays)) if delays else None}


def evaluate(historical, rules):
    report = {}
    for condition in ("as_released", "added_gaps"):
        totals = defaultdict(lambda: [0, 0, 0, 0, 0, 0, []])
        for key, row in historical.items():
            values = row[condition]
            flags = apply_rule(values, rules[key])
            count, raised, delays = event_counts(row["truth"], flags)
            false_samples = int((flags & ~row["truth"]).sum())
            for group in ("pooled", row["mission"]):
                t = totals[group]
                for index, value in enumerate((count, raised, len(delays), int(np.isfinite(values).sum()),
                                               len(values), false_samples)):
                    t[index] += value
                t[6].extend(delays)
        report[condition] = {}
        for group, (count, raised, hits, scored, samples, false_samples, delays) in totals.items():
            report[condition][group] = {
                "reference_events": count, "alerts": raised, "matched": hits, "false_alerts": raised - hits,
                "missed": count - hits, "event_precision": ratio(hits, raised), "event_recall": ratio(hits, count),
                "event_f1": ratio(2 * hits, count + raised), "scored_fraction": ratio(scored, samples),
                "false_events_per_1000_scored_samples": 1000 * ratio(raised - hits, scored),
                "false_alert_samples_per_1000_scored_samples": 1000 * ratio(false_samples, scored),
                "median_detection_delay_samples": float(np.median(delays)) if delays else None,
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/benchmark/nasa.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/policy-validation"))
    parser.add_argument("--budget", type=float,
                        help="Alert events per 1000 scored nominal validation samples. Default: half the baseline rate.")
    args = parser.parse_args()
    if args.out.exists() or (args.budget is not None and (not np.isfinite(args.budget) or args.budget <= 0)):
        parser.error("Choose a new output directory and a positive finite alert budget.")
    if sha256(args.data / "telemanom.zip") != FILES["telemanom.zip"][1]:
        raise ValueError("Unexpected Telemanom archive.")
    start = perf_counter()
    baseline = json.loads(args.baseline.read_text())
    validation, historical, references = prepare(load_nasa(args.data), baseline)
    original = {key: Rule(row["rolling_median"], 2, 1) for key, row in baseline["thresholds"].items()
                if key in validation}
    baseline_validation = examine(validation, {k: r.threshold for k, r in original.items()}, 2, 1)
    nominal_rate = baseline_validation["nominal_events_per_1000"]
    budget = args.budget if args.budget is not None else nominal_rate / 2
    score_limits = {q: limits(validation, q) for q in QUANTILES}
    candidates = []
    for q, c, r in product(QUANTILES, CONFIRMATION, RELEASE):
        row = examine(validation, score_limits[q], c, r)
        candidates.append(dict(row, quantile=q))
    eligible = [row for row in candidates if row["nominal_events_per_1000"] <= budget]

    def preference(row):
        delay = row["median_injected_delay_samples"]
        return (-row["injected_event_recall"], delay if delay is not None else float("inf"),
                row["nominal_alert_sample_fraction"], row["nominal_events_per_1000"])

    chosen = min(eligible, key=preference) if eligible else min(
        candidates, key=lambda row: (row["nominal_events_per_1000"], *preference(row))
    )
    selected = {key: Rule(value, chosen["confirmation_samples"], chosen["release_samples"])
                for key, value in score_limits[chosen["quantile"]].items()}
    # Historical test data is scored only after policy selection is fixed.
    report = {"selection": {"nominal_validation_budget_per_1000": budget,
                            "budget_met": bool(eligible), "candidate_grid": candidates,
                            "chosen": chosen,
                            "baseline": baseline_validation},
              "historical_replay": {"baseline": evaluate(historical, original),
                                    "selected": evaluate(historical, selected)}}
    report["elapsed_seconds"] = round(perf_counter() - start, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".policy-", dir=args.out.parent) as folder:
        staged = Path(folder) / "run"
        staged.mkdir()
        for kind, rules in (("baseline", original), ("selected", selected)):
            channels = {key: {"unit": "normalized", "cadence_ms": 1000, "jitter_ms": 0,
                              "center": baseline["scales"][key]["center"],
                              "spread": baseline["scales"][key]["spread"],
                              "reference": references[key], "rule": asdict(rule)}
                        for key, rule in rules.items()}
            profile = {"schema": 1, "name": f"nasa-historical-{kind}", "timebase": "synthetic_sample_clock",
                       "epoch": "2000-01-01T00:00:00Z",
                       "monitor": {"min_coverage": .90, "max_outside_reference": .15,
                                   "alert_events_per_1000": max(budget, 1e-6), "min_scored_samples": 100},
                       "channels": channels}
            (staged / f"{kind}.json").write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
        (staged / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(args.out)
    print("Selected from nominal validation and injected controls:")
    print(json.dumps(chosen, indent=2))
    for kind, result in report["historical_replay"].items():
        summary = result["as_released"]["pooled"]
        print(f"{kind:8} {summary['false_alerts']:4} false alerts · {summary['matched']:3} matched events "
              f"· F1 {summary['event_f1']:.3f}")


if __name__ == "__main__":
    main()
