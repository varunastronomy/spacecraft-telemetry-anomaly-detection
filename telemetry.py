"""Shared normalization, history sizes, and safe scalar arithmetic."""
from dataclasses import dataclass
from math import copysign
from struct import Struct

WINDOW = 16
MIN_CONTEXT = 4
_FLOAT32 = Struct("f")


def f32(value):
    try:
        return _FLOAT32.unpack(_FLOAT32.pack(value))[0]
    except OverflowError:
        return copysign(float("inf"), value)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


@dataclass(frozen=True)
class Scale:
    center: float
    spread: float

    @classmethod
    def fit(cls, values):
        import numpy as np

        finite = np.asarray(values)[np.isfinite(values)]
        if len(finite) == 0:
            raise ValueError("A channel needs observed training data.")
        center = float(np.median(finite))
        mad = float(np.median(np.abs(finite - center))) * 1.4826
        spread = mad or float(np.std(finite))
        return cls(center, spread if spread > 0 else max(abs(center) * 1e-5, 1e-8))

    def apply(self, values):
        import numpy as np

        normalized = (np.asarray(values, dtype=np.float32) - self.center) / self.spread
        return np.clip(normalized, -24, 24).astype(np.float32)


    def sample(self, value):
        centered = f32(f32(value) - f32(self.center))
        return f32(max(-24., min(24., f32(centered / f32(self.spread)))))
