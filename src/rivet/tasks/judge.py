"""Decides from outside whether a task succeeded. Nothing here trusts the controller's own report."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np

from rivet.sim import BenchObject, Robot
from rivet.tasks.places import Place, TaskLayout
from rivet.tasks.scenes import Command

Pose = tuple[np.ndarray, np.ndarray]
"""Position (m) and rotation matrix of an object."""


def has_tipped(kind: str, rotation: np.ndarray, config: Mapping[str, Any]) -> bool:
    """True if an object no longer rests the way it started.

    `config` is the `rest` section of `configs/tasks.yaml`. Kinds in `may_roll` lie on a round side
    and may turn about their long axis, which is their x axis.
    """
    if kind in config["may_roll"]:
        return abs(rotation[2, 0]) > math.sin(config["max_tilt_rad"])
    return rotation[2, 2] < math.cos(config["max_tilt_rad"])


def read_poses(robot: Robot) -> dict[str, Pose]:
    """Present poses of all objects, copied."""
    return {name: tuple(np.array(part) for part in robot.object_pose(name)) for name in robot.objects}


def find_problems(
    command: Command,
    layout: TaskLayout,
    items: Mapping[str, BenchObject],
    kinds: Mapping[str, str],
    before: Mapping[str, Pose],
    after: Mapping[str, Pose],
    config: Mapping[str, Any],
) -> list[str]:
    """Compare the bench before and after a task. An empty list means success.

    `items` gives the object data by kind, and `config` is the content of `configs/tasks.yaml`. If several
    objects are of the kind to fetch, one of them is wanted and the others must stay.
    """
    problems = []
    named = {name for name, kind in kinds.items() if command.kind in (None, kind)}
    if command.task == "fetch" and len(named) > 1:
        named = {max(named, key=lambda name: float(np.linalg.norm(after[name][0] - before[name][0])))}
    for name, kind in kinds.items():
        rotation = after[name][1]
        # The origin lies under the object, so it swings around when the object rolls. The middle does not.
        middle = np.array([0.0, 0.0, items[kind].size_m[2] / 2])
        position = after[name][0] + rotation @ middle - middle
        if has_tipped(kind, rotation, config["rest"]):
            problems.append(f"{name} tipped over")
        elif abs(position[2]) > config["judge"]["max_height_m"]:
            problems.append(f"{name} does not lie on the bench")
        elif name in named:
            place = command.place or layout.homes[kind]
            is_round = kind in config["judge"]["round"]
            if not _lies_inside(layout.places[place], position, rotation, items[kind].size_m, is_round):
                problems.append(f"{name} is not in {place}")
        elif np.linalg.norm(position - before[name][0]) > config["judge"]["max_shift_m"]:
            problems.append(f"{name} was moved, but not named")
    return problems


def _lies_inside(
    place: Place, position: np.ndarray, rotation: np.ndarray, size_m: np.ndarray, is_round: bool
) -> bool:
    """True if the outline of an object, seen from above, is completely inside a place."""
    if is_round:
        return place.contains(position, size_m[:2].max() / 2)
    corners = position[:2] + (size_m[:2] / 2 * [[1, 1], [1, -1], [-1, 1], [-1, -1]]) @ rotation[:2, :2].T
    return all(place.contains(corner) for corner in corners)


class ContactMonitor:
    """Watches every physics step for contacts that should not happen, and for joint speed."""

    def __init__(self, robot: Robot, speed_limits_rad_s: np.ndarray) -> None:
        self._robot = robot
        self._speed_limits = speed_limits_rad_s
        model = robot.model
        self._bodies = [model.body(body).name for body in model.geom_bodyid]
        base = model.body("base").id
        self._is_robot = np.array([model.body_rootid[body] == base for body in model.geom_bodyid])
        self._is_finger = np.array([body.startswith("finger_") for body in self._bodies])
        self._is_bench = np.array([model.geom(geom).name == "bench_top" for geom in range(model.ngeom)])
        self.collisions: set[str] = set()
        self.speed_ratio = 0.0
        """Highest joint speed so far, as a share of the design limits."""

    def update(self, moving: str | None) -> None:
        """Call after every physics step. Only the fingers may touch the object `moving`.

        Objects may lie on the bench. The object `moving` must not touch anything else either.
        """
        speeds = np.abs(self._robot.arm_speeds_rad_s) / self._speed_limits
        self.speed_ratio = max(self.speed_ratio, float(speeds.max()))
        for pair in self._robot.data.contact.geom[: self._robot.data.ncon]:
            for one, other in (pair, pair[::-1]):
                handled = self._bodies[other] == moving
                if self._is_robot[one] and not (self._is_finger[one] and handled):
                    self._add(one, other)
                elif self._bodies[one] == moving and not (self._is_bench[other] or self._is_finger[other]):
                    self._add(one, other)

    def held_object(self, names: Collection[str]) -> str | None:
        """The first of the named objects that a finger touches right now, or None."""
        for pair in self._robot.data.contact.geom[: self._robot.data.ncon]:
            for one, other in (pair, pair[::-1]):
                if self._is_finger[one] and self._bodies[other] in names:
                    return self._bodies[other]
        return None

    def _add(self, one: int, other: int) -> None:
        names = (self._robot.model.geom(geom).name or self._bodies[geom] for geom in (one, other))
        self.collisions.add(" and ".join(sorted(names)))
