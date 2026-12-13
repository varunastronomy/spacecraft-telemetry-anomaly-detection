"""Stateful rolling-median detector and the causal alert policy."""
from dataclasses import dataclass, field
from math import isfinite
from statistics import median

from telemetry import MIN_CONTEXT, WINDOW, Scale, f32


@dataclass(frozen=True)
class Rule:
    threshold: float
    confirm: int
    release: int

    def __post_init__(self):
        if (not isfinite(self.threshold) or self.threshold <= 0 or
                type(self.confirm) is not int or type(self.release) is not int or
                not 1 <= self.confirm <= 100 or not 1 <= self.release <= 100):
            raise ValueError("Use a positive finite threshold and integer confirmation/release lengths from 1 to 100.")


@dataclass
class Alarm:
    above: int = 0
    below: int = 0
    opened: int | None = None

    def reset(self):
        self.above = self.below = 0
        self.opened = None

    def step(self, value: float | None, index: int, rule: Rule):
        """Return the alert state at this sample without backdating it."""
        if value is None or not isfinite(value):
            self.reset()
            return False

        if value > rule.threshold:
            self.below = 0
            if self.opened is None:
                self.above += 1
                if self.above == rule.confirm:
                    self.opened = index
                    self.above = 0
        else:
            self.above = 0
            if self.opened is not None:
                self.below += 1
                if self.below == rule.release:
                    self.reset()
        return self.opened is not None


@dataclass
class ChannelState:
    history: list[float | None] = field(default_factory=list)
    alarm: Alarm = field(default_factory=Alarm)

    def score(self, value: float | None):
        known = [x for x in self.history if x is not None]
        result = None
        if value is not None and len(known) >= MIN_CONTEXT:
            recent = [x for x in self.history[-8:] if x is not None]
            residual = abs(f32(value - f32(median(recent or known))))
            result = max(residual, f32(f32(.20) * abs(value)))
        self.history.append(value)
        self.history = self.history[-WINDOW:]
        return result

    def gap(self, missing_slots: int):
        self.history = (self.history + [None] * min(WINDOW, missing_slots))[-WINDOW:]
        self.alarm.reset()


def rolling_scores(raw, scale: Scale):
    """Vectorized equivalent of ChannelState.score for historical replay."""
    import numpy as np

    from models import windows

    values = scale.apply(raw)
    context, observed, valid = windows(values)
    result = np.full(len(values), np.nan, dtype=np.float32)
    index = np.flatnonzero(valid)
    for chunk in np.array_split(index, max(1, (len(index) + 4095) // 4096)):
        if len(chunk):
            known_recent = observed[chunk, -8:].any(axis=1)
            past = context[chunk]
            center = np.nanmedian(past, axis=1)
            center[known_recent] = np.nanmedian(past[known_recent, -8:], axis=1)
            actual = values[chunk]
            result[chunk] = np.maximum(np.abs(actual - center), .20 * np.abs(actual))
    return result


def apply_rule(scores, rule: Rule):
    import numpy as np

    state = Alarm()
    return np.fromiter((state.step(score, index, rule) for index, score in enumerate(scores)),
                       dtype=bool, count=len(scores))
