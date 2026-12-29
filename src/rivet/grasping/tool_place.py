"""Picks an object with the tool in the hand and places it somewhere else."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from rivet.control import downward_rotation
from rivet.grasping.arm_mover import ArmMover, HandPose, MotionFailed
from rivet.grasping.attach import Attachment, why_not_attached
from rivet.grasping.hand import ObjectHold
from rivet.grasping.pick_place import PickPlaceResult
from rivet.sim import BenchObject


class ToolPlace:
    """Classical pick and place with suction or magnet. It reads exact object poses.

    The tool must already be locked to the hand; `ToolChanger` does that.
    """

    def __init__(self, mover: ArmMover, configs: Mapping[str, Any]) -> None:
        """Take the settings from the content of `configs/grasping.yaml`."""
        self._mover = mover
        self._robot = mover.robot
        self._checker = mover.planner.checker
        self._rules = configs["attach"]
        self._line_lengths_m = configs["pick_place"]["line_lengths_m"]

    def run(
        self,
        item: BenchObject,
        attachment: Attachment,
        goal_m: ArrayLike,
        goal_yaw_rad: float,
        rng: np.random.Generator,
    ) -> PickPlaceResult:
        """Move an object in its start pose to a goal on the bench.

        The hand ends above the released object, with the tool still locked.
        """
        tool = attachment.tool
        if not self._robot.tool_is_locked(tool):
            raise ValueError(f"the hand does not hold {tool}")
        self._hold: ObjectHold | None = None
        self._slip_m = 0.0
        self._mover.watch = self._watch_object
        try:
            self._run(item, attachment, np.asarray(goal_m, dtype=float), goal_yaw_rad, rng)
        except MotionFailed as failure:
            return PickPlaceResult(False, str(failure), self._slip_m)
        finally:
            self._mover.watch = None
        return PickPlaceResult(True, "placed", self._slip_m)

    def _run(
        self,
        item: BenchObject,
        attachment: Attachment,
        goal: np.ndarray,
        goal_yaw: float,
        rng: np.random.Generator,
    ) -> None:
        mover, robot, tool = self._mover, self._robot, attachment.tool
        self._checker.update_scene(robot)
        self._checker.hold(tool)
        position, rotation = robot.object_pose(item.name)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        poses = [
            (self._hand_over(attachment, position, yaw, turn), self._hand_over(attachment, goal, goal_yaw, turn))
            for turn in np.arange(4) * math.pi / 2
        ]
        pick, place = mover.choose(poses, self._line_lengths_m)
        mover.move_free(pick.hover_arm_rad, mover.free_limits, rng)
        mover.follow(pick.line)

        reason = why_not_attached(robot, tool, item, self._rules)
        if reason is not None:
            raise MotionFailed(reason)
        robot.attach_object(tool, item.name)
        self._hold = ObjectHold(robot, item.name)
        mover.move_line(pick.end_m, pick.hover_m, pick.rotation, mover.carry_limits)

        self._checker.update_scene(robot)
        self._checker.hold(tool, item.name)
        mover.move_free(place.hover_arm_rad, mover.carry_limits, rng)

        # The object may have moved while it was touched, so the end of the line is corrected.
        held, _ = robot.object_pose(item.name)
        hand, _ = robot.site_pose("grasp_tcp")
        end = goal + [0.0, 0.0, self._rules["release_height_m"]] + (hand - held)
        mover.move_line(place.hover_m, end, place.rotation, mover.carry_limits)
        self._hold = None
        robot.detach_object(tool, item.name)
        top = end + [0.0, 0.0, place.length_m]
        mover.move_line(end, top, place.rotation, mover.free_limits)
        self._checker.update_scene(robot)
        self._checker.hold(tool)

    def _hand_over(self, attachment: Attachment, position: np.ndarray, yaw: float, turn: float) -> HandPose:
        """`grasp_tcp` pose that presses the tool lightly on an object in its start pose."""
        rotation = downward_rotation(yaw + turn)
        tcp, hand_rotation = self._robot.site_pose("grasp_tcp")
        tip, _ = self._robot.site_pose(f"{attachment.tool}_tcp")
        c, s = math.cos(yaw), math.sin(yaw)
        x, y, z = attachment.point_m
        point = position + [c * x - s * y, s * x + c * y, z - self._rules["press_m"]]
        return point - rotation @ hand_rotation.T @ (tip - tcp), rotation

    def _watch_object(self) -> None:
        if self._hold is not None:
            self._slip_m = max(self._slip_m, self._hold.slip_m())
