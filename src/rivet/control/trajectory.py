"""Smooth joint trajectories within speed and acceleration limits."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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

    def scaled(self, share: float) -> ArmLimits:
        """The same limits multiplied by a factor, to leave room for servo overshoot."""
        return ArmLimits(self.speed_rad_s * share, self.acceleration_rad_s2 * share)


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


class BlendedPath:
    """Joint path through waypoints with rounded corners, as a function of `s` from 0 to `length`.

    Around each inner waypoint, the path leaves the straight line `blend` radians (along the path)
    early and joins the next line as much later. The direction and its first derivative change
    continuously, so the arm can pass the corner without stopping. The path cuts the corner,
    so it must be checked for collisions again after rounding.
    """

    def __init__(self, waypoints_rad: ArrayLike, blends_rad: Sequence[float]) -> None:
        points = np.array(waypoints_rad, dtype=float)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != len(ARM_JOINTS):
            raise ValueError(f"expected at least two waypoints of {len(ARM_JOINTS)} joints, got {points.shape}")
        moves = np.diff(points, axis=0)
        lengths = np.linalg.norm(moves, axis=1)
        if not (lengths > 0).all():
            raise ValueError("consecutive waypoints must differ")
        blends = np.array([0.0, *blends_rad, 0.0])
        if blends.shape != (len(points),) or not (blends[1:-1] > 0).all():
            raise ValueError("expected one positive blend per inner waypoint")
        if (blends[:-1] + blends[1:] > lengths + 1e-9).any():
            raise ValueError("neighbouring blends overlap")
        self.waypoints_rad = points
        directions = moves / lengths[:, None]

        # Each piece starts at `base` in direction `turn_from` and ends in `turn_from + turn`.
        pieces = []
        for i, direction in enumerate(directions):
            straight = lengths[i] - blends[i] - blends[i + 1]
            if straight > 1e-9:
                pieces.append((points[i] + blends[i] * direction, direction, 0 * direction, straight))
            if i + 1 < len(directions):
                blend = blends[i + 1]
                base = points[i + 1] - blend * direction
                pieces.append((base, direction, directions[i + 1] - direction, 2 * blend))
        base, turn_from, turn, piece_lengths = zip(*pieces)
        self._base, self._from, self._turn = np.array(base), np.array(turn_from), np.array(turn)
        self._lengths = np.array(piece_lengths)
        self._starts = np.concatenate([[0.0], np.cumsum(self._lengths)[:-1]])
        self.length = float(self._lengths.sum())

    def sample(self, s: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position and its first and second derivative along the path, one row per `s`."""
        s = np.clip(np.atleast_1d(np.asarray(s, dtype=float)), 0.0, self.length)
        k = np.searchsorted(self._starts, s, side="right") - 1
        length = self._lengths[k][:, None]
        x = (s - self._starts[k])[:, None] / length
        start, turn = self._from[k], self._turn[k]
        position = self._base[k] + length * (start * x + turn * (x**3 - x**4 / 2))
        first = start + turn * (3 * x**2 - 2 * x**3)
        second = turn * 6 * x * (1 - x) / length
        return position, first, second

    def grid(self, per_piece: int) -> np.ndarray:
        """Values of `s` that cover every straight and every corner with the same number of points."""
        x = np.linspace(0.0, 1.0, per_piece)
        return np.unique((self._starts[:, None] + self._lengths[:, None] * x).ravel())


class PathTrajectory:
    """Moves the arm along a blended path, resting only at its ends and slowing down in corners.

    The fastest speed profile within the limits is computed first and then averaged over a short
    time window, which removes its acceleration jumps. If the averaging pushes a joint over a
    limit, the whole move is stretched until every joint is within its limits again.
    """

    _GRID_STEP_S = 0.002
    _CORNER_SHARE = 0.6  # part of the acceleration limit that turning a corner may use up

    def __init__(self, path: BlendedPath, limits: ArmLimits, smoothing_time_s: float) -> None:
        """`smoothing_time_s` is the averaging window. Longer windows lower the jerk."""
        self.path = path
        s, speed = self._fastest_speeds(path, limits)
        step = self._GRID_STEP_S
        times = np.concatenate([[0.0], np.cumsum(2 * np.diff(s) / (speed[1:] + speed[:-1]))])
        speed = np.interp(np.arange(0.0, times[-1] + step, step), times, speed)
        # A Hann window is zero at both ends, so the averaged acceleration has no jumps.
        window = np.hanning(max(3, round(smoothing_time_s / step)) + 2)[1:-1]
        speed = np.concatenate([[0.0], np.convolve(speed, window / window.sum()), [0.0]])
        travelled = np.concatenate([[0.0], np.cumsum((speed[1:] + speed[:-1]) / 2 * step)])
        # Resampling changes the travelled length slightly; scale the speed to end exactly at the goal.
        scale = path.length / travelled[-1]
        self._s, self._speed = travelled * scale, speed * scale
        self._acceleration = np.gradient(self._speed, step)

        joint_speed, joint_acceleration = self._joint_motion(self._s, self._speed, self._acceleration)[1:]
        stretch = max(
            1.0,
            (np.abs(joint_speed) / limits.speed_rad_s).max(),
            math.sqrt((np.abs(joint_acceleration) / limits.acceleration_rad_s2).max()),
        )
        self._step_s = step * stretch
        self._speed /= stretch
        self._acceleration /= stretch**2
        self.duration_s = float(self._step_s * (len(self._s) - 1))

    @classmethod
    def _fastest_speeds(cls, path: BlendedPath, limits: ArmLimits) -> tuple[np.ndarray, np.ndarray]:
        """Fastest speed along the path at each grid point, starting and ending at rest."""
        s = np.union1d(np.linspace(0.0, path.length, 1000), path.grid(33))
        s = s[np.concatenate([[True], np.diff(s) > 1e-9])]
        s[-1] = path.length
        _, first, second = path.sample(s)
        first, second = np.abs(first) + 1e-12, np.abs(second) + 1e-12
        speed = np.minimum(
            (limits.speed_rad_s / first).min(axis=1),
            np.sqrt((cls._CORNER_SHARE * limits.acceleration_rad_s2 / second).min(axis=1)),
        )
        speed[0] = speed[-1] = 0.0
        # Limit speeding up in a forward pass, and slowing down in the same pass from the other end.
        for order in (range(1, len(s)), range(len(s) - 2, -1, -1)):
            for i in order:
                before = i - 1 if order.step == 1 else i + 1
                left = limits.acceleration_rad_s2 - second[before] * speed[before] ** 2
                gain = (left / first[before]).min()
                speed[i] = min(speed[i], math.sqrt(speed[before] ** 2 + 2 * gain * abs(s[i] - s[before])))
        return s, speed

    def _joint_motion(
        self, s: np.ndarray, speed: np.ndarray, acceleration: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        position, first, second = self.path.sample(s)
        speed, acceleration = speed[:, None], acceleration[:, None]
        return position, first * speed, second * speed**2 + first * acceleration

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint positions (rad), speeds (rad/s) and accelerations (rad/s^2) at a time.

        Times before the start or after the end return the resting start or goal pose.
        """
        if time_s <= 0 or time_s >= self.duration_s:
            at_rest = np.zeros(len(ARM_JOINTS))
            pose = self.path.waypoints_rad[0 if time_s <= 0 else -1]
            return pose.copy(), at_rest, at_rest.copy()
        i = min(int(time_s / self._step_s), len(self._s) - 2)
        ahead = time_s - i * self._step_s
        fraction = ahead / self._step_s
        change = self._acceleration[i + 1] - self._acceleration[i]
        acceleration = self._acceleration[i] + change * fraction
        # Between grid points the position follows the speed, so the targets have no steps.
        speed = self._speed[i] + (self._speed[i + 1] - self._speed[i]) * fraction
        s = self._s[i] + (self._speed[i] + speed) / 2 * ahead
        motion = self._joint_motion(np.array([s]), np.array([speed]), np.array([acceleration]))
        return motion[0][0], motion[1][0], motion[2][0]
