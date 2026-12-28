"""Straight hand lines, used to approach and leave a target."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from rivet.control.ik import IkSolver
from rivet.control.trajectory import ArmLimits

# A start pose further than this from the start of the line would make the arm jump.
_START_TOLERANCE_RAD = 0.005


class LineTrajectory:
    """Moves the arm smoothly through closely spaced poses, resting only at the first and last.

    The poses must be evenly spaced along the hand path. A cubic spline joins them, and a quintic
    time profile gives zero speed and acceleration at both ends. The duration is the shortest one
    that keeps every joint within its limits for this profile, but at least `min_duration_s`.
    """

    def __init__(self, poses_rad: ArrayLike, limits: ArmLimits, min_duration_s: float) -> None:
        self._poses = np.array(poses_rad, dtype=float)
        if self._poses.ndim != 2 or len(self._poses) < 3 or not min_duration_s > 0:
            raise ValueError("expected at least three poses and a positive duration")
        self._curvatures = self._spline_curvatures(self._poses)

        # Speed and acceleration for a duration of 1 s. They shrink with its first and second power.
        _, speeds, accelerations = self._motion(np.linspace(0.0, 1.0, 501))
        self.duration_s = float(
            max(
                min_duration_s,
                (np.abs(speeds) / limits.speed_rad_s).max(),
                math.sqrt((np.abs(accelerations) / limits.acceleration_rad_s2).max()),
            )
        )

    @staticmethod
    def _spline_curvatures(poses: np.ndarray) -> np.ndarray:
        """Second derivative at each pose, per pose interval, of the cubic spline through them.

        The curvature is taken as constant next to the ends, where nothing else defines it.
        """
        count = len(poses)
        matrix = np.zeros((count, count))
        right = np.zeros_like(poses)
        inner = np.arange(1, count - 1)
        matrix[inner, inner - 1] = matrix[inner, inner + 1] = 1.0
        matrix[inner, inner] = 4.0
        right[1:-1] = 6 * np.diff(poses, n=2, axis=0)
        matrix[0, :2] = matrix[-1, -2:] = (1.0, -1.0)
        return np.linalg.solve(matrix, right)

    def _motion(self, time: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position, speed and acceleration when the whole line takes 1 s, one row per time."""
        t = time[:, None]
        intervals = len(self._poses) - 1
        along = intervals * t**3 * (10 - 15 * t + 6 * t**2)
        along_speed = intervals * 30 * t**2 * (1 - t) ** 2
        along_acceleration = intervals * 60 * t * (1 - t) * (1 - 2 * t)

        i = np.clip(along[:, 0].astype(int), 0, intervals - 1)
        b = along - i[:, None]
        a = 1 - b
        p, q = self._poses[i], self._poses[i + 1]
        m, n = self._curvatures[i], self._curvatures[i + 1]
        position = a * p + b * q + ((a**3 - a) * m + (b**3 - b) * n) / 6
        first = q - p + ((1 - 3 * a**2) * m + (3 * b**2 - 1) * n) / 6
        second = a * m + b * n
        return position, first * along_speed, second * along_speed**2 + first * along_acceleration

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint positions (rad), speeds (rad/s) and accelerations (rad/s^2) at a time.

        Times before the start or after the end return the resting start or goal pose.
        """
        if time_s <= 0 or time_s >= self.duration_s:
            pose = self._poses[0 if time_s <= 0 else -1]
            return pose.copy(), np.zeros_like(pose), np.zeros_like(pose)
        position, speed, acceleration = self._motion(np.array([time_s / self.duration_s]))
        return position[0], speed[0] / self.duration_s, acceleration[0] / self.duration_s**2


def plan_line(
    solver: IkSolver,
    start_rad: ArrayLike,
    start_position_m: ArrayLike,
    end_position_m: ArrayLike,
    rotation: ArrayLike,
    limits: ArmLimits,
    point_spacing_m: float,
    min_duration_s: float,
) -> LineTrajectory | None:
    """Plan a straight `grasp_tcp` line with a fixed hand rotation, starting in arm pose `start_rad`.

    Every point is solved with `IkSolver.follow`, so the arm never switches to another solution.
    Returns None if any point is out of reach, so a line that cannot be finished is never started.
    Raises ValueError if `start_rad` does not put the hand at the start of the line.

    Collisions are not checked: near the bench the hand comes closer than the planning clearance.
    """
    start = np.asarray(start_rad, dtype=float)
    begin, end = np.asarray(start_position_m, dtype=float), np.asarray(end_position_m, dtype=float)
    length = float(np.linalg.norm(end - begin))
    if not length > 0 or not point_spacing_m > 0:
        raise ValueError("the line and the point spacing must be longer than zero")

    first = solver.follow(begin, rotation, start)
    if first is None or np.abs(first.arm_positions_rad - start).max() > _START_TOLERANCE_RAD:
        raise ValueError("the start pose does not put the hand at the start of the line")
    poses = [start]
    for share in np.linspace(0.0, 1.0, max(3, math.ceil(length / point_spacing_m) + 1))[1:]:
        solution = solver.follow(begin + share * (end - begin), rotation, poses[-1])
        if solution is None:
            return None
        poses.append(solution.arm_positions_rad)
    return LineTrajectory(poses, limits, min_duration_s)
