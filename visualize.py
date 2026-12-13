"""Render benchmark comparisons and annotated NASA telemetry from a saved run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import intervals
from models import METHODS

LABELS = ("Rolling median", "Temporal CNN")
COLORS = ("#546f8d", "#1c8c82")


def summary(run, output, supervised=None):
    data = json.loads((run / "benchmark.json").read_text())
    comparison = json.loads(supervised.read_text()) if supervised else {}
    specs = [
        ("ESA official", "esa_official"),
        ("ESA chronological", "esa_chronological"),
        ("NASA event", "nasa"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9), layout="constrained", sharey=True)
    legends = {}
    highest = .0
    for axis, (title, key) in zip(axes, specs):
        scores = []
        for method in METHODS:
            measures = [data[key]["metrics"][condition][method] for condition in ("clean", "missing_bursts")]
            scores.append([r["pooled"]["event_f1"] if key == "nasa" else r["f1"] for r in measures])
        labels, colors = list(LABELS), list(COLORS)
        if key in comparison:
            scores.append([comparison[key]["metrics"][condition]["f1"] for condition in
                           ("clean", "missing_bursts")])
            labels.append("Supervised random forest")
            colors.append("#b26730")
        width = .75 / len(scores)
        for index, (heights, label, color) in enumerate(zip(scores, labels, colors)):
            offset = (index - (len(scores) - 1) / 2) * width
            bars = axis.bar(np.arange(2) + offset, heights, width * .96, color=color, label=label)
            axis.bar_label(bars, fmt="%.3f", fontsize=9, padding=3)
            legends[label] = bars
            highest = max(highest, *heights)
        axis.set_title(title, color="#163555", fontweight="bold", fontsize=13)
        axis.set_xticks(range(2), ("As released", "Added gaps"))
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylim(0, min(1.04, highest + .15))
    axes[0].set_ylabel("Anomaly F1")
    fig.legend(legends.values(), legends.keys(), loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Historical spacecraft telemetry · held-out performance", color="#163555",
                 fontsize=17, fontweight="bold")
    fig.savefig(output / "benchmark-comparison.png", dpi=150)
    plt.close(fig)


def trace(run, output):
    frame = pd.read_csv(run / "nasa-example-trace.csv")
    info = json.loads((run / "nasa-example.json").read_text())
    fig, (signal, anomaly) = plt.subplots(2, 1, figsize=(13, 6.3), sharex=True, layout="constrained")
    signal.plot(frame["sample"], frame["value"], color="#183b58", lw=1)
    alarms = frame["temporal_cnn_alert"].to_numpy()
    labeled = frame["reference"].to_numpy()
    anomaly.plot(frame["sample"], frame["rolling_median_ratio"], color=COLORS[0], lw=.8, alpha=.65,
                 label="Rolling median")
    anomaly.plot(frame["sample"], frame["temporal_cnn_ratio"], color=COLORS[1], lw=.9, label="Temporal CNN")
    anomaly.axhline(1, color="#994836", ls="--", lw=.9, label="Calibration threshold")
    anomaly.scatter(frame.loc[alarms & ~labeled, "sample"], frame.loc[alarms & ~labeled, "temporal_cnn_ratio"],
                    s=8, color="#bd532b", label="CNN alert outside reference")
    for i, (start, end) in enumerate(intervals(labeled)):
        signal.axvspan(start, end, color="#9fb9dd", alpha=.36,
                       label="Reference anomaly" if i == 0 else None)
        anomaly.axvspan(start, end, color="#9fb9dd", alpha=.36)
    signal.legend(loc="upper right", framealpha=.95)
    anomaly.legend(loc="upper right", ncol=2, framealpha=.95)
    signal.set_ylabel("Released telemetry value")
    anomaly.set_ylabel("Score ÷ alert threshold")
    anomaly.set_yscale("symlog", linthresh=1)
    anomaly.set_xlabel("Index in the released NASA/JPL test trace")
    reference = np.flatnonzero(labeled)
    left = max(0, int(reference.min()) - 750) if reference.size else 0
    right = min(len(frame) - 1, int(reference.max()) + 750) if reference.size else len(frame) - 1
    for axis in (signal, anomaly):
        axis.set_xlim(left, right)
        axis.grid(axis="y", alpha=.18)
        axis.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"{info['mission']} · channel {info['channel']} · detail around reference anomalies",
                 color="#163555", fontsize=17, fontweight="bold")
    fig.savefig(output / "nasa-telemetry-review.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--out", type=Path, default=Path("example"))
    parser.add_argument("--supervised", type=Path, help="Optional ESA supervised results JSON.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary(args.run, args.out, args.supervised)
    if (args.run / "nasa-example-trace.csv").exists():
        trace(args.run, args.out)


if __name__ == "__main__":
    main()
