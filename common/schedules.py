"""Epsilon schedules. Each one maps an episode number to an epsilon value."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Constant:
    value: float

    def __call__(self, episode):
        return self.value


@dataclass(frozen=True)
class Linear:
    """Subtract a fixed step after every episode."""
    start: float
    step: float
    minimum: float = 0.0

    def __call__(self, episode):
        return max(self.start - self.step * episode, self.minimum)


@dataclass(frozen=True)
class Multiplicative:
    """Multiply by a fixed factor after every episode."""
    start: float
    factor: float
    minimum: float = 0.0

    def __call__(self, episode):
        return max(self.start * self.factor ** episode, self.minimum)


@dataclass(frozen=True)
class Exponential:
    """Decay from `maximum` towards `minimum`."""
    maximum: float
    minimum: float
    rate: float

    def __call__(self, episode):
        return self.minimum + (self.maximum - self.minimum) * math.exp(-self.rate * episode)
