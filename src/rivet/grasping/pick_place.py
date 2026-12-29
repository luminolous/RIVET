"""Picks an object from the bench with the fingers and places it somewhere else."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from rivet.control import LineTrajectory
from rivet.grasping.arm_mover import ArmMover, MotionFailed
from rivet.grasping.grasps import Grasp, grasp_pose
from rivet.grasping.hand import HandState, ObjectHold


@dataclass(frozen=True)
class PickPlaceResult:
    success: bool
    """True if every step was carried out. Where the object came to rest is not judged here."""
    reason: str
    """`placed`, or why the attempt ended."""
    slip_m: float = 0.0
    """Largest distance the object moved in the hand while it was carried."""


@dataclass(frozen=True)
class _Approach:
    """A hover pose and the straight line from there to the grasp or release pose."""

    length_m: float
    hover_arm_rad: np.ndarray
    hover_m: np.ndarray
    end_m: np.ndarray
    rotation: np.ndarray
    line: LineTrajectory


class PickPlace:
    """Classical pick and place for one object at a time. It reads exact object poses."""

    def __init__(self, mover: ArmMover, config: Mapping[str, Any]) -> None:
        """Take the settings from the `pick_place` section of `configs/grasping.yaml`."""
        self._mover = mover
        self._robot = mover.robot
        self._checker = mover.planner.checker
        self._config = config
        self._hold: ObjectHold | None = None
        self._slip_m = 0.0

    def run(
        self, name: str, grasp: Grasp, goal_m: ArrayLike, goal_yaw_rad: float, rng: np.random.Generator
    ) -> PickPlaceResult:
        """Move an object in its start pose to a goal on the bench. The arm must be at rest.

        The hand ends above the released object. Failed attempts are not repeated.
        """
        self._mover.sync()
        self._hold, self._slip_m = None, 0.0
        self._checker.hold(None)
        self._mover.watch = self._watch_object
        try:
            self._run(name, grasp, np.asarray(goal_m, dtype=float), goal_yaw_rad, rng)
        except MotionFailed as failure:
            return PickPlaceResult(False, str(failure), self._slip_m)
        finally:
            self._mover.watch = None
            self._checker.hold(None)
        return PickPlaceResult(True, "placed", self._slip_m)

    def _run(
        self, name: str, grasp: Grasp, goal: np.ndarray, goal_yaw: float, rng: np.random.Generator
    ) -> None:
        mover = self._mover
        mover.open_hand(grasp.open_radius_m)
        self._checker.update_scene(self._robot)

        position, rotation = self._robot.object_pose(name)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        pick, place = self._choose(grasp, position, yaw, goal, goal_yaw)
        mover.move_free(pick.hover_arm_rad, mover.free_limits, rng)
        mover.follow(pick.line)
        mover.close_hand(grasp.squeeze_rad)
        self._hold = ObjectHold(self._robot, name)
        mover.move_line(pick.end_m, pick.hover_m, pick.rotation, mover.carry_limits)

        self._checker.update_scene(self._robot)
        self._checker.hold(name)
        mover.move_free(place.hover_arm_rad, mover.carry_limits, rng)

        # The object may have moved a little in the hand, so the end of the line is corrected.
        held, _ = self._robot.object_pose(name)
        hand, _ = self._robot.site_pose("grasp_tcp")
        end = goal + [0.0, 0.0, self._config["release_height_m"]] + (hand - held)
        mover.move_line(place.hover_m, end, place.rotation, mover.carry_limits)
        self._hold = None
        mover.open_hand(grasp.open_radius_m)
        top = end + [0.0, 0.0, place.length_m]
        mover.move_line(end, top, place.rotation, mover.free_limits)

    def _choose(
        self, grasp: Grasp, start: np.ndarray, start_yaw: float, goal: np.ndarray, goal_yaw: float
    ) -> tuple[_Approach, _Approach]:
        """Choose the hand turn that works at the start and the goal and moves the joints least."""
        turns = np.arange(4) * math.pi / 2 if grasp.round else (0.0, math.pi)
        pick_failed = True
        options = []
        for turn in turns:
            pick = self._approach(grasp, start, start_yaw, turn, self._mover.arm_rad)
            if pick is None:
                continue
            pick_failed = False
            place = self._approach(grasp, goal, goal_yaw, turn, pick.hover_arm_rad)
            if place is not None:
                moved = np.abs(pick.hover_arm_rad - self._mover.arm_rad).max()
                carried = np.abs(place.hover_arm_rad - pick.hover_arm_rad).max()
                options.append((moved + carried, pick, place))
        if not options:
            raise MotionFailed("start out of reach" if pick_failed else "goal out of reach")
        return min(options, key=lambda option: option[0])[1:]

    def _approach(
        self, grasp: Grasp, position: np.ndarray, yaw: float, turn: float, from_arm: np.ndarray
    ) -> _Approach | None:
        end, rotation = grasp_pose(grasp, position, yaw, turn)
        for length in self._config["line_lengths_m"]:
            hover = end + [0.0, 0.0, length]
            solution = self._mover.solver.solve_goal(hover, rotation, from_arm)
            if solution is None or not self._checker.is_free(solution.arm_positions_rad):
                continue
            arm = solution.arm_positions_rad
            line = self._mover.line(arm, hover, end, rotation, self._mover.free_limits)
            if line is not None:
                return _Approach(length, arm, hover, end, rotation, line)
        return None

    def _watch_object(self) -> None:
        if self._hold is not None:
            self._slip_m = max(self._slip_m, self._hold.slip_m())
            if self._mover.hand.state is HandState.LOST:
                raise MotionFailed("dropped")
