# Spacecraft Telemetry Anomaly Detection

![Concept illustration of a research satellite above Earth for Spacecraft Telemetry Anomaly Detection](assets/spacecraft-telemetry-cover.webp)

<sub>Concept cover created with ImageGen. The plots and GIFs below use recorded telemetry and saved benchmark results.</sub>

Project 1 of the Digantara portfolio. A CPU benchmark and scoring tool for historical satellite telemetry. It compares a statistical forecaster and a compact PyTorch model on two independent releases, then measures what changes when blocks of observations are missing. A separate supervised comparison measures the benefit of labeled ESA training segments.

## Animated examples

### NASA/JPL telemetry replay

![Archived SMAP channel E-13 replay showing a labeled interval, one CNN alert inside it, and two alerts outside it](assets/nasa-telemetry-replay.gif)

A short window from the historical SMAP E-13 trace. The blue band marks a reference anomaly. Cyan marks the CNN alert inside the band, and orange marks alerts outside it. [Full telemetry review](example/nasa-telemetry-review.png)

### Shadow replay and alert policy

![Loop comparing recorded alert outcomes, the missing-data stress test, and restart and rollback verification](assets/shadow-policy-results.gif)

The animation compares the original and validation-selected rolling policies on the historical NASA test, then shows the local restart, retry, drift, and rollback checks. [Saved replay verification](example/shadow-verification.json)

![Clean and missing-data anomaly F1 from held-out spacecraft telemetry](example/benchmark-comparison.png)

## Shadow replay upgrades

A validation-selected rolling policy reduced unmatched alerts on the historical NASA test from **438 to 375**, while the number of matched events went from **58 to 56**. The restartable replay validates the telemetry schema, journals alerts and checkpoints, monitors data quality, and supports versioned rollback. A local test replay verified restarts and rollback on **12,258 recorded readings** with controlled input faults. [Shadow runbook](SHADOW_MODE.md) · [Policy comparison](example/policy-validation.json) · [Replay verification](example/shadow-verification.json)

![Historical NASA alert count, matched events, and median detection delay for both rolling policies](assets/shadow-policy-summary.webp)

## Results

| Holdout and scoring unit | Model | As released F1 | Added gaps F1 |
| --- | --- | ---: | ---: |
| ESA official segments | Rolling median | 0.182 | 0.219 |
| ESA official segments | Temporal CNN | 0.244 | 0.224 |
| ESA official segments | Supervised random forest | **0.887** | **0.854** |
| ESA chronological segments | Rolling median | 0.197 | 0.225 |
| ESA chronological segments | Temporal CNN | 0.093 | 0.162 |
| ESA chronological segments | Supervised random forest | **0.888** | **0.837** |
| NASA events | Rolling median | 0.193 | 0.154 |
| NASA events | Temporal CNN | 0.171 | 0.104 |

- **ESA OPS-SAT** contains 2,123 segments from nine channels and 303,493 readings. The official holdout has 529 segments. The separate chronological experiment has 425 test segments after excluding segments that cross split boundaries. The supervised forest reached **0.888 segment F1** on the chronological test. Its F1 fell to **0.837** after the gap stress test.
- **NASA/JPL SMAP and MSL** contain **81 unique test traces, 509,555 test readings, and 104 reference anomaly events** after joining the overlapping SMAP P-2 annotation rows. On the original readings the rolling baseline matched 58 events and raised 438 unmatched alerts. Event precision was 11.7% and recall was 55.8%. Median delay among matched events was 25 samples. The compact CNN raised more false alerts, especially after adding gaps.

![An actual NASA/JPL telemetry trace with annotated anomaly intervals and the predictions from both models](example/nasa-telemetry-review.png)

The trace is one example with a detected event and an unmatched alert. The table aggregates the full test sets. [Benchmark and split records](example/benchmark.json) · [Supervised ESA experiment](example/esa-supervised.json) · [NASA per-channel results](example/nasa-channels.csv)

## Evaluation design

- **ESA segment classification.** In the official protocol, the published development segments provide an earlier fit partition and a later validation partition within each channel. The official test remains held out. The separate chronological protocol splits the full release by timestamp and drops intervals crossing the split boundaries. Both forecasting models learn from nominal fit segments. Their alert cutoffs use the 95th percentile of nominal validation segment scores. The supervised forest uses labeled fit segments with class weighting and selects a score cutoff on validation F1. Its inputs describe the raw waveform, excluding segment identifiers, timestamps, and label-derived features.
- **NASA event detection.** Fit on the first 75% of each released training trace and calibrate on the final 25%, treating the training trace as nominal. Fit and calibration windows do not cross the partition. The labeled test traces stay separate. Merge repeated intervals within a physical trace. Require two consecutive scores above the 99.5th-percentile calibration threshold and issue the alert at the confirming sample.
- **Causal and missing-data checks.** Both forecasters use up to 16 past samples with at least four observed. They predict the current reading with a rolling median or a small temporal CNN. The score combines forecast error with a level-excursion term. The stress condition removes blocks selected independently of the labels, retaining about 85% of the original readings. Thresholds are frozen before stress testing.
- **Scoring.** ESA evaluates labeled segments. NASA matches alert intervals to reference events one to one and reports unadjusted sample average precision, event precision and recall, retained coverage, and delay. Unscored reference events can still count as misses. Use the score for ranking and screening. Holdout precision and the stage-specific quality flags are the evidence for analyst review.

## Reproduce

Python 3.11 or later. The reference comparison took about three minutes on an Intel Core i7-7500U with four threads. The archive downloader verifies SHA-256 checksums before accepting input.

```bash
python -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python data.py
python -m unittest -v test_benchmark
python benchmark.py
python esa_supervised.py
python visualize.py --supervised runs/esa-supervised/supervised.json
```

### Run the scorer

Use a time-ordered CSV with a numeric `value` column. Keep the original sample order and represent missing observations as empty values. For a saved bundle, choose a channel represented in its training data. Use only model bundles you trained or whose source you trust.

```bash
python score.py --input runs/benchmark/nasa-example-trace.csv \
  --bundle runs/benchmark/nasa.json --channel E-13 --out runs/replay
```

The command writes `scores.csv` and `quality.json`. NASA alerts are reported as half-open sample intervals. ESA bundles return a segment score and an alert, nominal, or abstain decision.

## Data sources

[ESA OPS-SAT release](https://zenodo.org/records/15108715) · [OPS-SAT benchmark paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12041257/) · [NASA/JPL Telemanom study](https://arxiv.org/abs/1802.04431) · [NASA test archive mirror](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)

<details>
<summary>Cover generation prompt</summary>

Create a wide GitHub cover illustration for Spacecraft Telemetry Anomaly Detection. Show a plausible civilian research satellite at the right above a softly lit blue Earth limb, against dark navy space. Add a restrained abstract cyan telemetry trace near the satellite. On the left render exactly “SPACECRAFT TELEMETRY” and “ANOMALY DETECTION” in large, crisp white type. Keep the background quiet and the title mobile-readable. No logos, extra text, or chart numbers.

</details>
