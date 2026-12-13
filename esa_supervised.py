"""Separate ESA segment benchmark using the released anomaly labels in training."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from benchmark import CONDITIONS, esa_chronological, esa_official, stressed
from data import FILES, load_opssat, sha256
from metrics import classification, ratio
from models import Scale

METHOD = "random_forest"


def describe(values, scale):
    values = scale.apply(values)
    observed = np.isfinite(values)
    n = int(observed.sum())
    if n < 6 or n < .5 * len(values):
        return None
    signal = values[observed]
    center = np.median(signal)
    low, high = np.quantile(signal, [.05, .95])
    delta = np.diff(values)
    delta = np.abs(delta[np.isfinite(delta)])
    if len(delta) < 2:
        return None
    # Features use the values and their order only, without channel IDs, time
    # stamps, clip durations, or benchmark annotations.
    return np.asarray([
        center, low, high, high - low, signal.std(), np.median(np.abs(signal - center)),
        np.quantile(np.abs(signal), .95), np.max(np.abs(signal)),
        np.median(delta), np.quantile(delta, .95), delta.max(),
        (np.diff(np.sign(signal - center)) != 0).mean(), signal[-1] - signal[0],
    ], dtype=np.float32)


def score_segment(values, scale, model):
    vector = describe(values, scale)
    return np.nan if vector is None else float(model.predict_proba(vector[None, :])[0, 1])


def run(name, split, target, seed):
    train, validation, testing, dropped = split
    nominal = defaultdict(list)
    for row in train:
        if not row.anomaly:
            nominal[row.channel].append(row.values)
    scales = {channel: Scale.fit(np.concatenate(series)) for channel, series in nominal.items()}
    labels, features = [], []
    for row in train:
        if row.channel in scales:
            vector = describe(row.values, scales[row.channel])
            if vector is not None:
                features.append(vector)
                labels.append(row.anomaly)
    forest = RandomForestClassifier(n_estimators=160, min_samples_leaf=4,
                                    class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    forest.fit(np.stack(features), labels)
    if forest.classes_.tolist() != [False, True]:
        raise ValueError("Both segment classes are required in the fit set.")

    def assess(rows, condition):
        records, vectors, positions = [], [], []
        for row in rows:
            values = stressed(row.values, condition, f"esa:{row.key}", seed)
            vector = describe(values, scales[row.channel]) if row.channel in scales else None
            if vector is not None:
                positions.append(len(records))
                vectors.append(vector)
            records.append({"segment": row.key, "channel": row.channel, "condition": condition,
                            "anomaly": row.anomaly, "samples": len(values),
                            "available": int(np.isfinite(values).sum()), "score": np.nan})
        table = pd.DataFrame(records)
        if vectors:
            table.loc[positions, "score"] = forest.predict_proba(np.stack(vectors))[:, 1]
        return table

    cal = assess(validation, "clean")
    grid = np.arange(.05, .951, .025)
    validation_f1 = [f1_score(cal.anomaly, cal.score > candidate, zero_division=0) for candidate in grid]
    best = int(np.argmax(validation_f1))
    threshold = float(grid[best])
    results = {}
    samples = []
    for condition in CONDITIONS:
        table = assess(testing, condition)
        table["alert"] = table.score > threshold
        report = classification(table.anomaly.to_numpy(), table.alert.to_numpy(), table.score.to_numpy())
        report["input_availability"] = ratio(int(table.available.sum()), int(table.samples.sum()))
        results[condition] = report
        samples.append(table)
    pd.concat(samples).to_csv(target / f"{name}-segments.csv", index=False)
    joblib.dump(forest, target / f"{name}.joblib", compress=3)
    (target / f"{name}.json").write_text(json.dumps({
        "name": name, "granularity": "segment", "model_type": METHOD, "scores_are_probabilities": False,
        "scales": {key: asdict(value) for key, value in scales.items()},
        "thresholds": {"fallback": {METHOD: threshold}}
    }, indent=2) + "\n")
    return {"metrics": results, "threshold": threshold, "validation_f1": validation_f1[best],
            "fit_segments": len(features), "positive_fit_segments": int(sum(labels)),
            "validation_segments": len(validation), "test_segments": len(testing), "boundary_exclusions": dropped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/esa-supervised"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    if not 0 <= args.seed < 2**32:
        parser.error("Use a seed from 0 to 2³²−1.")
    for name in ("opssat-dataset.csv", "opssat-segments.csv"):
        if sha256(args.data / name) != FILES[name][1]:
            raise ValueError(f"Unexpected OPS-SAT release: {name}")
    rows = load_opssat(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".esa-supervised-", dir=args.out.parent) as temp:
        staged = Path(temp) / "results"
        staged.mkdir()
        report = {name: run(name, split(rows), staged, args.seed) for name, split in
                  (("esa_official", esa_official), ("esa_chronological", esa_chronological))}
        (staged / "supervised.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(args.out)
    for name, item in report.items():
        print(name, {condition: round(values["f1"], 3) for condition, values in item["metrics"].items()})


if __name__ == "__main__":
    main()
