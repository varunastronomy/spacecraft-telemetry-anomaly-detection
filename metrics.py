"""Coverage-aware, unadjusted sample and one-to-one event metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from telemetry import ratio


def percentile(values, quantile):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(np.quantile(finite, quantile, method="higher")) if len(finite) else None


def segment_score(values):
    score = percentile(values, .95)
    return np.nan if score is None else score


def intervals(flags):
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return list(zip(edges[::2], edges[1::2]))


def confirmed_alarms(score, threshold):
    """Require two consecutive exceedances, without moving the alert earlier."""
    exceeds = np.isfinite(score) & (score > threshold)
    return exceeds & np.r_[False, exceeds[:-1]]


def event_counts(truth, alerts):
    return match_intervals(intervals(truth), intervals(alerts))


def match_intervals(actual, predicted):
    """One-to-one greedy matching on sorted, non-overlapping half-open intervals."""
    i, j = 0, 0
    delays = []
    while i < len(actual) and j < len(predicted):
        start, end = actual[i]
        first, last = predicted[j]
        if last <= start:
            j += 1
        elif end <= first:
            i += 1
        else:
            delays.append(max(0, int(first - start)))
            i += 1
            j += 1
    return len(actual), len(predicted), delays


def classification(labels, alerts, score):
    observed = np.isfinite(score)
    tp = int((labels & alerts).sum())
    fp = int((~labels & alerts).sum())
    fn = int(labels.sum()) - tp
    tn = int((~labels).sum()) - fp
    ranked = np.where(observed, score, -1)
    return {
        "evaluated_segments": len(labels), "anomalous_segments": tp + fn, "coverage": float(observed.mean()),
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "balanced_accuracy": (ratio(tp, tp + fn) + ratio(tn, tn + fp)) / 2,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "average_precision": float(average_precision_score(labels, ranked)),
        "roc_auc": float(roc_auc_score(labels, ranked)),
        "false_alerts_per_100_nominal_segments": 100 * ratio(fp, fp + tn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
