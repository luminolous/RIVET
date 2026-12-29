"""Collision-free joint paths: a direct move if possible, otherwise RRT-Connect with shortcuts."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from rivet.control import BlendedPath
from rivet.planning.collision import CollisionChecker
from rivet.sim import ARM_JOINTS, Robot


@dataclass(frozen=True)
class Plan:
    path: BlendedPath
    direct: bool
    """True if the straight joint move was free, so no search was needed."""


class _Tree:
    """Arm poses that are linked to a root by free moves."""

    def __init__(self, root: np.ndarray, joint_weights: np.ndarray) -> None:
        self._weights = joint_weights
        self._poses = np.empty((256, len(root)))
        self._poses[0] = root
        self._parents = [-1]

    def pose(self, index: int) -> np.ndarray:
        return self._poses[index]

    def add(self, pose: np.ndarray, parent: int) -> int:
        index = len(self._parents)
        if index == len(self._poses):
            self._poses = np.concatenate([self._poses, np.empty_like(self._poses)])
        self._poses[index] = pose
        self._parents.append(parent)
        return index

    def nearest(self, pose: np.ndarray) -> int:
        offsets = (self._poses[: len(self._parents)] - pose) * self._weights
        return int(np.argmin(np.einsum("ij,ij->i", offsets, offsets)))

    def branch(self, index: int) -> list[np.ndarray]:
        """Poses from a node back to the root."""
        poses = []
        while index != -1:
            poses.append(self._poses[index].copy())
            index = self._parents[index]
        return poses


class PathPlanner:
    """Plans arm moves around the objects in a scene. The start and goal are joint poses."""

    def __init__(self, robot: Robot, config: Mapping[str, Any]) -> None:
        """Take the settings from `configs/planning.yaml`."""
        self._config = config
        self.checker = CollisionChecker(
            robot, config["clearance_m"], config["joint_reach_m"], config["max_motion_per_check_m"]
        )
        self._limits = robot.arm_limits_rad

    def plan(self, start_rad: ArrayLike, goal_rad: ArrayLike, rng: np.random.Generator) -> Plan | None:
        """Find a free path, or None if the start or goal is blocked or the search gives up.

        Call `checker.update_scene` first if the fingers or objects have moved, and `checker.hold`
        if the hand has picked up or let go of an object.
        """
        start = np.array(start_rad, dtype=float)
        goal = np.array(goal_rad, dtype=float)
        lower, upper = self._limits.T
        for pose in (start, goal):
            if pose.shape != (len(ARM_JOINTS),) or not ((pose >= lower - 1e-6) & (pose <= upper + 1e-6)).all():
                raise ValueError(f"expected {len(ARM_JOINTS)} joint positions within the limits, got {pose}")
        if np.array_equal(start, goal):
            raise ValueError("start and goal are the same pose")
        if not (self.checker.is_free(start) and self.checker.is_free(goal)):
            return None
        if self.checker.move_is_free(start, goal):
            return Plan(BlendedPath([start, goal], []), direct=True)
        for _ in range(self._config["max_paths"]):
            waypoints = self._search(start, goal, rng)
            if waypoints is None:
                return None
            path = self._round_corners(self._shorten(waypoints, rng))
            if path is not None:
                return Plan(path, direct=False)
            # A corner sits right at the clearance limit, so another path is needed.
        return None

    def _search(
        self, start: np.ndarray, goal: np.ndarray, rng: np.random.Generator
    ) -> list[np.ndarray] | None:
        weights = self.checker.joint_reach_m
        near_tree, far_tree = _Tree(start, weights), _Tree(goal, weights)
        near_is_start = True
        deadline = time.perf_counter() + self._config["max_time_s"]
        for _ in range(self._config["max_iterations"]):
            if time.perf_counter() > deadline:
                return None
            sample = rng.uniform(*self._limits.T)
            reached = self._extend(near_tree, near_tree.nearest(sample), sample)
            if reached is not None:
                target = near_tree.pose(reached).copy()
                node = far_tree.nearest(target)
                while node is not None and not np.array_equal(far_tree.pose(node), target):
                    node = self._extend(far_tree, node, target)
                if node is not None:
                    near, far = near_tree.branch(reached), far_tree.branch(node)
                    joined = near[::-1] + far[1:]
                    return joined if near_is_start else joined[::-1]
            near_tree, far_tree = far_tree, near_tree
            near_is_start = not near_is_start
        return None

    def _extend(self, tree: _Tree, node: int, target: np.ndarray) -> int | None:
        """Grow a tree one step from a node toward a target. Returns the new node if the move is free."""
        origin = tree.pose(node).copy()
        distance = np.linalg.norm((target - origin) * self.checker.joint_reach_m)
        step = self._config["step_m"]
        pose = target if distance <= step else origin + (target - origin) * step / distance
        return tree.add(pose, node) if self.checker.move_is_free(origin, pose) else None

    def _shorten(self, waypoints: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
        """Replace random stretches of the path with straight moves where those are free and shorter."""
        weights = self.checker.joint_reach_m
        points = waypoints
        for _ in range(self._config["shortcut_attempts"]):
            if len(points) == 2:
                break
            lengths = [np.linalg.norm((b - a) * weights) for a, b in zip(points, points[1:])]
            ends = np.cumsum(lengths)
            first, last = np.sort(rng.uniform(0.0, ends[-1], 2))
            i, j = (min(int(np.searchsorted(ends, cut)), len(lengths) - 1) for cut in (first, last))
            if i == j:
                continue
            a = points[i + 1] + (points[i] - points[i + 1]) * (ends[i] - first) / lengths[i]
            b = points[j + 1] + (points[j] - points[j + 1]) * (ends[j] - last) / lengths[j]
            if self.checker.move_is_free(a, b):
                points = self._without_repeats([*points[: i + 1], a, b, *points[j + 1 :]])
        # Drop waypoints that a straight move can skip.
        i = 0
        while i < len(points) - 2:
            if self.checker.move_is_free(points[i], points[i + 2]):
                del points[i + 1]
            else:
                i += 1
        return points

    @staticmethod
    def _without_repeats(points: list[np.ndarray]) -> list[np.ndarray]:
        """Remove points that nearly coincide with the one before, but always keep both ends."""
        kept = [points[0]]
        for point in points[1:-1]:
            if min(np.abs(point - kept[-1]).max(), np.abs(point - points[-1]).max()) > 1e-3:
                kept.append(point)
        return [*kept, points[-1]]

    def _round_corners(self, points: list[np.ndarray]) -> BlendedPath | None:
        """Round every corner as far as it stays free, or return None if one cannot be rounded."""
        lengths = [np.linalg.norm(b - a) for a, b in zip(points, points[1:])]
        blends = [
            min(self._config["max_blend_rad"], before / 2, after / 2)
            for before, after in zip(lengths, lengths[1:])
        ]
        for i in range(len(blends)):
            while not self._corner_is_free(points[i : i + 3], blends[i]):
                blends[i] /= 2
                if blends[i] < self._config["min_blend_rad"]:
                    return None
        return BlendedPath(points, blends)

    def _corner_is_free(self, corner: list[np.ndarray], blend: float) -> bool:
        path = BlendedPath(corner, [blend])
        middle = np.linalg.norm(corner[1] - corner[0])
        poses, _, _ = path.sample(np.linspace(middle - blend, middle + blend, 17))
        return all(self.checker.move_is_free(a, b) for a, b in zip(poses, poses[1:]))
