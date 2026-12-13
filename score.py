"""Score one saved, calibrated channel from a CSV with a value column."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import torch

from esa_supervised import METHOD as FOREST, score_segment as supervised_score
from metrics import confirmed_alarms, intervals, segment_score
from models import Forecaster, METHODS, Scale, WINDOW, scores


def run(input_csv, profile, channel, method, output):
    metadata = json.loads(profile.read_text())
    supervised = metadata.get("model_type") == FOREST
    method = method or (FOREST if supervised else "temporal_cnn")
    if (supervised != (method == FOREST) or channel not in metadata["scales"]
            or (not supervised and metadata["window"] != WINDOW)):
        raise ValueError("The bundle is incompatible or has no calibration for this channel.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    values = pd.to_numeric(pd.read_csv(input_csv)["value"], errors="raise").to_numpy(dtype=np.float32)
    if values.size == 0 or np.isinf(values).any():
        raise ValueError("Pass at least one reading and use empty cells for missing values.")

    scale = Scale(**metadata["scales"][channel])
    if supervised:
        model = joblib.load(profile.with_suffix(".joblib"))
        summary = supervised_score(values, scale, model)
        report = {"bundle": metadata["name"], "channel": channel, "method": method,
                  "threshold": metadata["thresholds"]["fallback"][method], "samples": int(values.size),
                  "observed": int(np.isfinite(values).sum()), "scores_are_probabilities": False,
                  "segment_score": summary if np.isfinite(summary) else None}
        report["decision"] = ("alert" if summary > report["threshold"] else "nominal") \
            if np.isfinite(summary) else "abstain"
        detail = pd.DataFrame({"sample": np.arange(len(values)), "value": values})
        return write_outputs(output, report, detail)

    model = Forecaster()
    model.load_state_dict(torch.load(profile.with_suffix(".pt"), map_location="cpu", weights_only=True))
    model.eval()
    result = scores(values, scale, model)[method]
    limit = metadata["thresholds"].get(channel, metadata["thresholds"]["fallback"])[method]
    scored = np.isfinite(result)
    report = {"bundle": metadata["name"], "channel": channel, "method": method, "threshold": limit,
              "samples": int(values.size), "observed": int(np.isfinite(values).sum()),
              "scored": int(scored.sum()), "scores_are_probabilities": False}
    detail = pd.DataFrame({
        "sample": np.arange(len(values)), "value": values, "score": result,
        "quality": np.select([~np.isfinite(values), scored],
                             ["missing_input", "scored"], default="insufficient_history")
    })
    if metadata["granularity"] == "segment":
        summary = segment_score(result)
        report.update(segment_score=summary if np.isfinite(summary) else None,
                      decision=("alert" if summary > limit else "nominal") if np.isfinite(summary) else "abstain")
    else:
        alarm = confirmed_alarms(result, limit)
        detail["alert"] = alarm
        report["alert_intervals_samples_half_open"] = [[int(a), int(b)] for a, b in intervals(alarm)]

    return write_outputs(output, report, detail)


def write_outputs(output, report, detail):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".scoring-", dir=output.parent) as directory:
        staged = Path(directory) / "results"
        staged.mkdir()
        detail.to_csv(staged / "scores.csv", index=False)
        (staged / "quality.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True, help="JSON file next to its matching .pt weights.")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--method", choices=(*METHODS, FOREST))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        result = run(args.input, args.bundle, args.channel, args.method, args.out)
    except (KeyError, ValueError, OSError) as error:
        parser.exit(2, f"Scoring error: {error}\n")
    print(f"Processed {result['samples']:,} samples. Products at {args.out}.")


if __name__ == "__main__":
    main()
