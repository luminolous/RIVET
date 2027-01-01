"""The wrong reading of an object's place, in training and in the run. Plan: Sections 2.3 and 2.4."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

from rivet.control import HandKinematics
from rivet.policy.execution import Policy

_TRAINING, _RUN = 1, 2  # keep the random numbers of both apart


def direction_bank(seed: int, moves: int, count: int) -> np.ndarray:
    """Unit vectors along the bench, as moves x count x 2. They do not depend on the size of the error."""
    angle = np.random.default_rng((seed, _TRAINING)).uniform(0, 2 * np.pi, (moves, count))
    return np.stack([np.cos(angle), np.sin(angle)], -1).astype(np.float32)


def shift_far(
    pose: torch.Tensor, hand_position: torch.Tensor, offset_m: torch.Tensor, near_m: float
) -> torch.Tensor:
    """Object poses (batch x 7) as read: moved by `offset_m` (batch x 2) if the hand is far from the object."""
    far = (hand_position - pose[:, :3]).norm(dim=-1) > near_m
    return torch.cat([pose[:, :2] + offset_m * far[:, None], pose[:, 2:]], dim=-1)


def scene_direction(
    seed: int, place_m: np.ndarray, size_m: float, scenes: Mapping[str, Any]
) -> np.ndarray:
    """Direction of the error in one scene, the same for every policy.

    An object that lies `size_m` further in this direction would still lie where objects are placed.
    `scenes` is that part of `configs/tasks.yaml`.
    """
    low, high = np.array([scenes["area_m"][axis] for axis in "xy"]).T
    nearest, farthest = scenes["radius_range_m"]
    rng = np.random.default_rng((seed, _RUN))
    for _ in range(1000):
        angle = rng.uniform(0, 2 * np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        there = place_m[:2] + size_m * direction
        if (there >= low).all() and (there <= high).all() and nearest <= np.linalg.norm(there) <= farthest:
            return direction
    raise ValueError(f"scene {seed} has no room for an object {size_m} m beside {place_m[:2]}")


def error_sizes(run: str, error_m: float, correction: Mapping[str, Any]) -> tuple[float, float]:
    """Size of the error before and from the step of the correction on, for run O, C or N."""
    larger = error_m + correction["size_m"]
    return {"O": (error_m, error_m), "C": (larger, error_m), "N": (larger, larger)}[run[0]]


class WrongSight:
    """Runs a policy on a wrong reading, and notes the course of the first steps.

    It takes the place of a `Policy` in `run_scene`. A policy with exact poses gets a wrong pose. A policy
    with eyes gets its own estimate, moved by the same amount.
    """

    def __init__(
        self,
        policy: Policy,
        study: Mapping[str, Any],
        scenes: Mapping[str, Any],
        true_position: Callable[[], np.ndarray],
    ) -> None:
        """`true_position` tells where the named object is now. It decides between near and far only."""
        self._policy = policy
        self._near_m = study["sight"]["near_m"]
        self._correction = study["correction"]
        self._scenes = scenes
        self._true_position = true_position
        self._kinematics = HandKinematics()
        self.uses_exact_poses = policy.uses_exact_poses
        if not self.uses_exact_poses:
            self._eyes_look = policy._eyes.look
            policy._eyes.look = self._look

    def prepare(self, seed: int, run: str, error_m: float) -> None:
        """Call before every scene."""
        self._seed = seed
        self._sizes_m = error_sizes(run, error_m, self._correction)

    def start(self, *command: Any) -> None:
        self._policy.start(*command)
        self._step = 0
        self.direction: np.ndarray | None = None
        self.course: dict[str, list[Any]] = {"hand_m": [], "fastest_rad_s": [], "distance_m": [], "offset_m": []}

    def act(self, observation: Mapping[str, np.ndarray], object_pose: np.ndarray | None = None) -> np.ndarray:
        hand = self._kinematics.pose(observation["arm_positions_rad"])[0]
        true = np.array(self._true_position() if object_pose is None else object_pose[:3], float)
        if self.direction is None:
            self.direction = scene_direction(self._seed, true, self._correction["size_m"], self._scenes)
        size = self._sizes_m[self._step >= self._correction["step"]]
        distance = float(np.linalg.norm(hand - true))
        self._offset = size * self.direction * (distance > self._near_m)
        if self._step <= self._correction["last_step"]:
            values = hand, float(np.abs(observation["arm_speeds_rad_s"]).max()), distance, self._offset
            for entry, value in zip(self.course.values(), values):
                entry.append(value)
        self._step += 1
        if object_pose is None:
            return self._policy.act(observation)
        pose = np.array(object_pose, float)
        pose[:2] += self._offset
        return self._policy.act(observation, pose)

    def _look(self, observation: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        known = self._eyes_look(observation)
        estimate = known["estimate"].copy()
        estimate[:2] += self._offset
        return {**known, "estimate": estimate}
