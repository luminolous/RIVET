"""Picks an object from the bench with the fingers and places it somewhere else."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from rivet.grasping.arm_mover import Approach, ArmMover, MotionFailed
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
    moved: bool = True
    """False if no way was found and the arm stayed where it was."""
    ready: bool = True
    """True if the hand is empty and clear of the bench, so another attempt can start."""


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

        The hand ends above the released object. Failed attempts are not repeated, but the hand is
        emptied and raised again if possible.
        """
        self._mover.sync()
        self._hold, self._slip_m = None, 0.0
        self._pick: Approach | None = None
        self._checker.hold()
        self._mover.watch = self._watch_object
        try:
            self._run(name, grasp, np.asarray(goal_m, dtype=float), goal_yaw_rad, rng)
        except MotionFailed as failure:
            moved = self._pick is not None
            return PickPlaceResult(False, str(failure), self._slip_m, moved, not moved or self._recover(grasp))
        finally:
            self._mover.watch = None
            self._checker.hold()
        return PickPlaceResult(True, "placed", self._slip_m)

    def _run(
        self, name: str, grasp: Grasp, goal: np.ndarray, goal_yaw: float, rng: np.random.Generator
    ) -> None:
        mover = self._mover
        mover.open_hand(grasp.open_radius_m)
        self._checker.update_scene(self._robot)

        position, rotation = self._robot.object_pose(name)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        # The hand turn relative to the object must be the same at the start and the goal.
        # A round object can be held from any side, so in-between turns follow if the first ones fail.
        quarters = np.arange(4) * math.pi / 2
        choices = [quarters, quarters + math.pi / 6, quarters + math.pi / 3] if grasp.round else [(0.0, math.pi)]
        for turns in choices:
            poses = [(grasp_pose(grasp, position, yaw, t), grasp_pose(grasp, goal, goal_yaw, t)) for t in turns]
            try:
                pick, place = mover.choose(name, poses, self._config["line_lengths_m"])
                break
            except MotionFailed:
                if turns is choices[-1]:
                    raise
        self._pick = pick
        mover.move_free(pick.hover_arm_rad, mover.free_limits, rng)
        mover.follow(pick.line)
        mover.close_hand(grasp.squeeze_rad)
        self._hold = ObjectHold(self._robot, name)
        mover.move_line(pick.end_m, pick.hover_m, pick.rotation, mover.carry_limits)

        self._checker.update_scene(self._robot)
        self._checker.hold(name, mover.max_carry_tilt_rad)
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

    def _recover(self, grasp: Grasp) -> bool:
        """Empty the hand and raise it after a failure. Returns True if that worked."""
        mover, pick = self._mover, self._pick
        mover.watch = None
        carrying = self._hold is not None and mover.hand.state is HandState.HOLDING
        try:
            mover.halt()
            if carrying:
                if not np.allclose(mover.arm_rad, pick.hover_arm_rad, atol=1e-3):
                    return False  # the object cannot be put down here
                # No way to the goal was found, so the object goes back to where it was.
                mover.move_line(pick.hover_m, pick.end_m, pick.rotation, mover.carry_limits)
            mover.open_hand(grasp.open_radius_m)
            self._checker.hold()
            self._checker.update_scene(self._robot)
            return self._checker.is_free(mover.arm_rad) or mover.lift(self._config["line_lengths_m"])
        except MotionFailed:
            return False

    def _watch_object(self) -> None:
        if self._hold is not None:
            self._slip_m = max(self._slip_m, self._hold.slip_m())
            if self._mover.hand.state is HandState.LOST:
                raise MotionFailed("dropped")
