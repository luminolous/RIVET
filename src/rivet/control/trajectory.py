"""Smooth point-to-point joint trajectories within speed and acceleration limits."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from rivet.sim import ARM_JOINTS

# Peaks of the first and second derivative of 10 s^3 - 15 s^4 + 6 s^5 for s from 0 to 1.
_PEAK_SPEED = 15 / 8
_PEAK_ACCELERATION = 10 / math.sqrt(3)


@dataclass(frozen=True)
class ArmLimits:
    """Largest allowed speed and acceleration per arm joint, in the order of `ARM_JOINTS`."""

    speed_rad_s: np.ndarray
    acceleration_rad_s2: np.ndarray

    def __post_init__(self) -> None:
        for values in (self.speed_rad_s, self.acceleration_rad_s2):
            if values.shape != (len(ARM_JOINTS),) or not (np.isfinite(values) & (values > 0)).all():
                raise ValueError(f"expected {len(ARM_JOINTS)} positive limits, got {values}")

    @classmethod
    def from_config(cls, arm_limits: Mapping[str, Mapping[str, float]]) -> ArmLimits:
        """Build the limits from the `arm_limits` section of `configs/motion.yaml`."""
        return cls(
            speed_rad_s=np.array([arm_limits[j]["speed_rad_s"] for j in ARM_JOINTS], dtype=float),
            acceleration_rad_s2=np.array(
                [arm_limits[j]["acceleration_rad_s2"] for j in ARM_JOINTS], dtype=float
            ),
        )


class JointTrajectory:
    """Moves all arm joints from one pose to another, starting and stopping together.

    A quintic time profile gives zero speed and acceleration at both ends. The duration
    is the shortest one that keeps every joint within its limits for this profile.
    Joint position limits are not checked here; `Robot.set_arm_targets` does that.
    """

    def __init__(self, start_rad: ArrayLike, goal_rad: ArrayLike, limits: ArmLimits) -> None:
        self._start = np.array(start_rad, dtype=float)
        self._goal = np.array(goal_rad, dtype=float)
        for pose in (self._start, self._goal):
            if pose.shape != (len(ARM_JOINTS),) or not np.isfinite(pose).all():
                raise ValueError(f"expected {len(ARM_JOINTS)} finite joint positions, got {pose}")
        distance = np.abs(self._goal - self._start)
        self.duration_s = float(
            max(
                (_PEAK_SPEED * distance / limits.speed_rad_s).max(),
                np.sqrt(_PEAK_ACCELERATION * distance / limits.acceleration_rad_s2).max(),
            )
        )

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint positions (rad), speeds (rad/s) and accelerations (rad/s^2) at a time.

        Times before the start or after the end return the resting start or goal pose.
        """
        at_rest = np.zeros(len(ARM_JOINTS))
        # The end is tested first, so a trajectory without motion never divides by zero.
        if time_s >= self.duration_s:
            return self._goal.copy(), at_rest, at_rest.copy()
        if time_s <= 0:
            return self._start.copy(), at_rest, at_rest.copy()
        s = time_s / self.duration_s
        move = self._goal - self._start
        position = self._start + move * s**3 * (10 - 15 * s + 6 * s**2)
        speed = move * 30 * s**2 * (1 - s) ** 2 / self.duration_s
        acceleration = move * 60 * s * (1 - s) * (1 - 2 * s) / self.duration_s**2
        return position, speed, acceleration
