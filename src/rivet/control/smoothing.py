"""Turns joint targets that arrive a few times per second into smooth motion."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


class TargetSmoother:
    """Rounds the corners between joint targets and keeps speed and acceleration within limits.

    The motion runs through the middle between every two targets and turns smoothly in between
    (a quadratic B-spline). It trails the targets by half a period.
    """

    def __init__(
        self, start: ArrayLike, speed: ArrayLike, acceleration: ArrayLike, limits: ArrayLike, period_s: float
    ) -> None:
        """`limits` holds the lower and upper joint limit in two columns. Targets come every `period_s`."""
        self._before = self._last = self._next = np.array(start, dtype=float)
        self._wanted = self._next
        self._speed = np.asarray(speed, dtype=float)
        self._acceleration = np.asarray(acceleration, dtype=float)
        self._lower, self._upper = np.asarray(limits, dtype=float).T
        self._period_s = period_s

    @property
    def target(self) -> np.ndarray:
        """The latest target after the limits were applied."""
        return self._next.copy()

    def add(self, target: ArrayLike) -> np.ndarray:
        """Start the next period toward a target. Returns the target after the limits were applied."""
        period = self._period_s
        target = np.asarray(target, dtype=float)
        speed_before = (self._next - self._last) / period
        gain = self._acceleration * period
        # The joint moves as fast as the target itself, plus some speed to catch up. That part stays
        # low enough to brake in time, so the joint does not swing past a target that stops.
        target_speed = (target - self._wanted) / period
        # Losing `gain` every period from a speed v, the joint still covers v + (v - gain) + ... periods.
        behind = np.abs(self._wanted - self._next) / (gain * period)
        periods = np.floor((np.sqrt(1 + 8 * behind) - 1) / 2)
        catching_up = np.sign(self._wanted - self._next) * gain * (behind / (periods + 1) + periods / 2)
        speed = np.clip(target_speed + catching_up, speed_before - gain, speed_before + gain)
        speed = np.clip(speed, -self._speed, self._speed)
        self._wanted = target
        self._before, self._last = self._last, self._next
        self._next = np.clip(self._last + speed * period, self._lower, self._upper)
        return self._next.copy()

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and speed at a time since the last `add`, from zero to one period."""
        share = time_s / self._period_s
        first, second = self._last - self._before, self._next - self._last
        position = (self._before + self._last) / 2 + share * first + share**2 / 2 * (second - first)
        speed = (first + share * (second - first)) / self._period_s
        return position, speed
