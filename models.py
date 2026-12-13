"""Masked causal forecasting models shared by both telemetry benchmarks."""
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch
from torch import nn

WINDOW = 16
MIN_CONTEXT = 4
METHODS = ("rolling_median", "temporal_cnn")


@dataclass(frozen=True)
class Scale:
    center: float
    spread: float

    @classmethod
    def fit(cls, values):
        finite = np.asarray(values)[np.isfinite(values)]
        if len(finite) == 0:
            raise ValueError("A channel needs observed training data.")
        center = float(np.median(finite))
        mad = float(np.median(np.abs(finite - center))) * 1.4826
        spread = mad or float(np.std(finite))
        return cls(center, spread if spread > 0 else max(abs(center) * 1e-5, 1e-8))

    def apply(self, values):
        normalized = (np.asarray(values, dtype=np.float32) - self.center) / self.spread
        return np.clip(normalized, -24, 24).astype(np.float32)


def windows(series):
    """Window i ends immediately before sample i. Padding and gaps are missing."""
    padded = np.pad(np.asarray(series, dtype=np.float32), (WINDOW, 0), constant_values=np.nan)
    history = sliding_window_view(padded, WINDOW + 1)
    context, target = history[:, :-1], history[:, -1]
    observed = np.isfinite(context)
    valid = np.isfinite(target) & (observed.sum(axis=1) >= MIN_CONTEXT)
    return context, observed, valid


def encode(context, observed):
    filled = np.where(observed, context, 0).astype(np.float32)
    previous = np.maximum.accumulate(np.where(observed, np.arange(WINDOW), -1), axis=1)[:, -1]
    latest = filled[np.arange(len(filled)), np.maximum(previous, 0)]
    return np.stack((filled, observed), axis=1).astype(np.float32), latest


class Forecaster(nn.Module):
    """Small temporal convolution predicting a residual from persistence."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(2, 12, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(12, 12, 5, padding=2), nn.GELU())
        self.head = nn.Linear(12 * WINDOW, 1)

    def forward(self, context, latest):
        return latest + self.head(self.features(context).flatten(1))[:, 0]


def train_model(series, seed, epochs, max_windows):
    rng = np.random.default_rng(seed)
    tensors, lasts, targets = [], [], []
    for sequence, per_sequence_limit in series:
        context, _, valid = windows(sequence)
        eligible = np.flatnonzero(valid)
        if not len(eligible):
            continue
        chosen = rng.choice(eligible, min(per_sequence_limit, len(eligible)), replace=False)
        samples = context[chosen].copy()
        # Development-only random missing inputs train the mask channel.
        dropped = rng.random(samples.shape) < .05
        dropped[dropped.sum(axis=1) > WINDOW - MIN_CONTEXT] = False
        samples[dropped] = np.nan
        observed = np.isfinite(samples)
        usable = observed.sum(axis=1) >= MIN_CONTEXT
        encoded, latest = encode(samples[usable], observed[usable])
        tensors.append(encoded)
        lasts.append(latest)
        targets.append(sequence[chosen[usable]])
    X, L, y = [np.concatenate(items) for items in (tensors, lasts, targets)]
    chosen = rng.choice(len(y), min(len(y), max_windows), replace=False)
    X, L, y = [torch.from_numpy(column[chosen]) for column in (X, L, y)]
    torch.manual_seed(seed)
    model = Forecaster()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    loss_function = nn.SmoothL1Loss()
    model.train()
    history = []
    for _ in range(epochs):
        losses = []
        for index in torch.randperm(len(y)).split(256):
            loss = loss_function(model(X[index], L[index]), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
    model.eval()
    return model, {"fit_windows": len(y), "training_huber_loss": history,
                   "parameters": sum(p.numel() for p in model.parameters())}


@torch.inference_mode()
def scores(values, scale, model):
    """Both models use the same causal history, support mask, and level term."""
    normalized = scale.apply(values)
    context, observed, valid = windows(normalized)
    predictions = {name: np.full(len(values), np.nan, dtype=np.float32) for name in METHODS}
    index = np.flatnonzero(valid)
    for group in np.array_split(index, max(1, (len(index) + 4095) // 4096)):
        if not len(group):
            continue
        chunk, known = context[group], observed[group]
        median = np.nanmedian(chunk[:, -8:], axis=1) if known[:, -8:].any(axis=1).all() else None
        if median is None:
            recent = known[:, -8:].any(axis=1)
            median = np.nanmedian(chunk, axis=1)
            median[recent] = np.nanmedian(chunk[recent, -8:], axis=1)
        batch, latest = encode(chunk, known)
        cnn = model(torch.from_numpy(batch), torch.from_numpy(latest)).numpy()
        actual = normalized[group]
        for name, forecast in zip(METHODS, (median, cnn)):
            predictions[name][group] = np.maximum(np.abs(actual - forecast), .20 * np.abs(actual))
    return predictions


def erase_bursts(values, seed):
    """Hide unlabelled blocks chosen independently of the ground truth."""
    result = np.array(values, copy=True, dtype=np.float32)
    size = max(3, min(48, round(len(values) * .08)))
    complete_blocks = len(values) // size
    if complete_blocks:
        rng = np.random.default_rng(seed)
        count = max(1, round(.15 * len(values) / size))
        for start in rng.choice(complete_blocks, min(count, complete_blocks), replace=False) * size:
            result[start:start + size] = np.nan
    return result
