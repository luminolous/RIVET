"""Carries out a whole task with the classical controller, one object after the other."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rivet.grasping import ArmMover, Grasp, PickPlace, PickPlaceResult
from rivet.tasks.judge import has_tipped
from rivet.tasks.places import Slot, TaskLayout
from rivet.tasks.scenes import Command


@dataclass(frozen=True)
class Move:
    """One attempt to move an object."""

    name: str
    place: str
    reason: str
    slip_m: float


@dataclass
class TaskResult:
    """What the controller did. Whether the task succeeded is judged from outside, by `judge`."""

    finished: bool = False
    """True if every named object was put down in its place, as far as the controller knows."""
    reason: str = ""
    moves: list[Move] = field(default_factory=list)
    time_s: float = 0.0

    @property
    def repeats(self) -> int:
        """Number of moves that were a second attempt."""
        return len(self.moves) - len({move.name for move in self.moves})


class TaskRunner:
    """Finds the objects a command names and brings them to their places. It reads exact poses."""

    def __init__(
        self,
        mover: ArmMover,
        layout: TaskLayout,
        grasps: Mapping[str, Grasp],
        configs: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """`configs` holds the content of `grasping.yaml` and `tasks.yaml` by name."""
        self._mover = mover
        self._robot = mover.robot
        self._layout = layout
        self._grasps = grasps
        self._pick_place = PickPlace(mover, configs["grasping"]["pick_place"])
        self._config = configs["tasks"]["run"]
        self._rest_config = configs["tasks"]["rest"]
        self.moving: str | None = None
        """The object the robot is working on right now."""
        self.result = TaskResult()
        """The result so far, with every attempt that has ended."""

    def run(self, command: Command, kinds: Mapping[str, str], rng: np.random.Generator) -> TaskResult:
        """Carry out a command. `kinds` gives the kind of every object on the bench by its name.

        The nearest object that the hand can get at goes first. An object that is blocked waits until
        others are gone. An object whose move failed is tried once more, after all the others.
        """
        result = self.result = TaskResult()
        waiting = [name for name, kind in kinds.items() if command.kind in (None, kind)]
        attempts = dict.fromkeys(waiting, 0)
        start_s = self._robot.data.time
        limit_s = self._config["time_limit_s"] * len(waiting)
        self._mover.sync()
        while waiting and not result.reason:
            for name in sorted(waiting, key=lambda name: (attempts[name], self._distance_m(name))):
                if has_tipped(kinds[name], self._robot.object_pose(name)[1], self._rest_config):
                    result.reason = f"{name} tipped over"
                    break
                place = command.place or self._layout.homes[kinds[name]]
                outcome = self._move(name, kinds, place, rng)
                if not outcome.moved:
                    continue  # blocked or out of reach; perhaps another object has to go first
                attempts[name] += 1
                result.moves.append(Move(name, place, outcome.reason, outcome.slip_m))
                if outcome.success:
                    waiting.remove(name)
                elif not outcome.ready:
                    result.reason = f"{name}: {outcome.reason}, hand not free"
                elif attempts[name] >= self._config["max_attempts"]:
                    result.reason = f"{name}: {outcome.reason}"
                break
            else:
                result.reason = f"no way to move {', '.join(waiting)}"
            if self._robot.data.time - start_s > limit_s:
                result.reason = result.reason or "timeout"
        self.moving = None
        result.finished = not waiting and not result.reason
        result.reason = result.reason or "finished"
        result.time_s = self._robot.data.time - start_s
        return result

    def _move(
        self, name: str, kinds: Mapping[str, str], place: str, rng: np.random.Generator
    ) -> PickPlaceResult:
        self.moving = name
        outcome = PickPlaceResult(False, "no free slot", moved=False)
        for position, yaw in self._free_slots(name, kinds, place):
            outcome = self._pick_place.run(name, self._grasps[kinds[name]], position, yaw, rng)
            if outcome.moved:
                break
        return outcome

    def _free_slots(self, name: str, kinds: Mapping[str, str], place: str) -> list[Slot]:
        others = [self._robot.object_pose(other)[0][:2] for other in kinds if other != name]
        radius = self._config["slot_radius_m"]
        return [
            slot
            for slot in self._layout.slots(kinds[name], place)
            if all(np.linalg.norm(slot[0][:2] - other) > radius for other in others)
        ]

    def _distance_m(self, name: str) -> float:
        hand, _ = self._robot.site_pose("grasp_tcp")
        return float(np.linalg.norm(self._robot.object_pose(name)[0][:2] - hand[:2]))
