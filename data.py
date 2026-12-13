"""Fetch checksum-pinned releases and load the original evaluation units."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ESA = "https://zenodo.org/api/records/15108715/files"
FILES = {
    "opssat-dataset.csv": (
        f"{ESA}/dataset.csv/content", "b524177da6f516d5c9f63c7acbc385341f0ad42046ef20c1bed2d25e51b98f02"
    ),
    "opssat-segments.csv": (
        f"{ESA}/segments.csv/content", "d5201e9e751eb2a53a0ff7c11567dc4239f594ea4b479b2aa66fe67ddcbcb9ba"
    ),
    "telemanom.zip": (
        "https://www.kaggle.com/api/v1/datasets/download/patrickfleith/nasa-anomaly-detection-dataset-smap-msl",
        "6084d3ee3906381f2c98aa3773b6b2d77c82413503faa78f962196582e873733"
    ),
}


@dataclass(frozen=True)
class Segment:
    key: str
    channel: str
    values: np.ndarray
    start: pd.Timestamp
    end: pd.Timestamp
    anomaly: bool
    official_train: bool


@dataclass(frozen=True)
class Channel:
    key: str
    mission: str
    train: np.ndarray
    test: np.ndarray
    labels: np.ndarray


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(root, name):
    url, expected = FILES[name]
    path = root / name
    if path.is_file() and sha256(path) == expected:
        print(f"Verified {name}", flush=True)
        return
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix=".telemetry-", dir=root) as directory:
        staged = Path(directory) / name
        with urlopen(Request(url, headers={"User-Agent": "telemetry-benchmark/1.0"}), timeout=90) as response:
            with staged.open("wb") as file:
                for block in iter(lambda: response.read(1 << 20), b""):
                    file.write(block)
                    digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}. See README for the exact source release.")
        staged.replace(path)
    print(f"Fetched and verified {name}", flush=True)


def load_opssat(root):
    manifest = pd.read_csv(root / "opssat-dataset.csv").set_index("segment", verify_integrity=True)
    samples = pd.read_csv(root / "opssat-segments.csv")
    samples["timestamp"] = pd.to_datetime(samples["timestamp"], utc=True)
    if samples.duplicated(["channel", "timestamp"]).any():
        raise ValueError("ESA timestamps overlap within a channel.")
    result = []
    for key, group in samples.groupby("segment"):
        group = group.sort_values("timestamp")
        meta = manifest.loc[key]
        for field in ("channel", "anomaly", "train"):
            if not group[field].eq(meta[field]).all():
                raise ValueError(f"ESA metadata disagrees for segment {key}: {field}")
        values = group["value"].to_numpy(dtype=np.float32)
        if len(values) != meta["len"] or not np.isfinite(values).all():
            raise ValueError(f"Unexpected ESA samples for segment {key}")
        result.append(Segment(str(key), str(meta["channel"]), values, group["timestamp"].iat[0],
                              group["timestamp"].iat[-1], bool(meta["anomaly"]), bool(meta["train"])))
    if len(result) != len(manifest):
        raise ValueError("An ESA segment is missing from the time-series file.")
    return result


def load_nasa(root):
    result = []
    with ZipFile(root / "telemanom.zip") as archive:
        names = set(archive.namelist())
        with archive.open("labeled_anomalies.csv") as file:
            rows = pd.read_csv(file)

        def read(split, key):
            member = f"data/data/{split}/{key}.npy"
            if member not in names:
                raise ValueError(f"Missing {member}")
            array = np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
            if array.ndim != 2 or array.shape[1] < 1 or not np.isfinite(array[:, 0]).all():
                raise ValueError(f"Unexpected NASA data in {member}")
            return array[:, 0].astype(np.float32)

        for key, group in rows.groupby("chan_id", sort=True):
            train, test = read("train", key), read("test", key)
            if group["spacecraft"].nunique() != 1 or not group["num_values"].eq(len(test)).all():
                raise ValueError(f"Inconsistent NASA metadata for {key}")
            # The release has two overlapping SMAP P-2 label rows. Apply both
            # to the same physical trace, counting each sample only once.
            labels = np.zeros(len(test), dtype=bool)
            for ranges in group["anomaly_sequences"]:
                for start, end in ast.literal_eval(ranges):
                    if not 0 <= start <= end < len(labels):
                        raise ValueError(f"Anomaly bounds out of range in {key}: {(start, end)}")
                    labels[start:end + 1] = True
            result.append(Channel(key, group["spacecraft"].iat[0], train, test, labels))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda name: fetch(args.data, name), FILES))


if __name__ == "__main__":
    main()
