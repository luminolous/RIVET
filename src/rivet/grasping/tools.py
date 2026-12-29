"""Takes the suction and magnet tools from the dock and puts them back."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from rivet.control import ArmLimits
from rivet.grasping.arm_mover import ArmMover, MotionFailed


@dataclass(frozen=True)
class ToolResult:
    success: bool
    reason: str
    """`locked` or `returned`, or why the attempt ended."""
    offset_m: float = 0.0
    """Distance of the handle from its place in the hand, just before the lock closed."""
    angle_rad: float = 0.0
    """Angle of the handle from its place in the hand, just before the lock closed."""


class ToolChanger:
    """Picks up and returns one tool at a time. The dock has a slot site for each tool.

    The lock stands in for a mechanical coupling. It only closes when all three pads press on the
    handle and the handle sits well in the hand.
    """

    def __init__(self, mover: ArmMover, config: Mapping[str, Any]) -> None:
        """Take the settings from the `tools` section of `configs/grasping.yaml`."""
        self._mover = mover
        self._robot = mover.robot
        self._checker = mover.planner.checker
        self._config = config
        self._open_radius_m = config["handle_width_m"] / 2 + config["clearance_m"]

    @property
    def held_tool(self) -> str | None:
        """The tool that is locked to the hand."""
        for tool in ("tool_suction", "tool_magnet"):
            if self._robot.tool_is_locked(tool):
                return tool
        return None

    def pick_up(self, tool: str, rng: np.random.Generator) -> ToolResult:
        """Take a tool from the dock. The hand must be empty; it ends above the dock."""
        if self.held_tool is not None:
            raise ValueError(f"the hand already holds {self.held_tool}")
        mover, config = self._mover, self._config
        offset = angle = 0.0
        try:
            mover.open_hand(self._open_radius_m)
            self._checker.hold(None)
            self._checker.update_scene(self._robot)
            hand, rotation = self._hand_at(*self._robot.object_pose(tool))
            hover = hand + [0.0, 0.0, config["line_length_m"]]
            self._move_above(hover, rotation, mover.free_limits, rng)
            mover.move_line(hover, hand, rotation, mover.free_limits)
            mover.close_hand(config["squeeze_rad"])
            offset, angle = self._error_in_hand(tool)
            if not mover.hand.all_touching:
                raise MotionFailed("not all pads touch the handle")
            if offset > config["max_lock_offset_m"] or angle > config["max_lock_angle_rad"]:
                raise MotionFailed("handle does not sit well in the hand")
            self._robot.set_tool_lock(tool, True)
            mover.move_line(hand, hover, rotation, mover.carry_limits)
        except MotionFailed as failure:
            return ToolResult(False, str(failure), offset, angle)
        self._checker.update_scene(self._robot)
        self._checker.hold(tool)
        return ToolResult(True, "locked", offset, angle)

    def return_tool(self, rng: np.random.Generator) -> ToolResult:
        """Put the held tool back into its slot. The empty hand ends above the dock."""
        tool = self.held_tool
        if tool is None:
            raise ValueError("the hand holds no tool")
        mover, config = self._mover, self._config
        try:
            # The slot, not the last place of the tool, is the target, so errors do not add up.
            hand, rotation = self._hand_at(*self._robot.site_pose(f"{tool}_slot"))
            hand = hand + [0.0, 0.0, config["release_height_m"]]
            hover = hand + [0.0, 0.0, config["line_length_m"]]
            self._move_above(hover, rotation, mover.carry_limits, rng)
            mover.move_line(hover, hand, rotation, mover.carry_limits)
            self._robot.set_tool_lock(tool, False)
            mover.open_hand(self._open_radius_m)
            self._checker.hold(None)
            self._checker.update_scene(self._robot)
            mover.move_line(hand, hover, rotation, mover.free_limits)
        except MotionFailed as failure:
            return ToolResult(False, str(failure))
        return ToolResult(True, "returned")

    def _hand_at(self, tool_m: np.ndarray, tool_rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`grasp_tcp` pose that puts `tool_mount` on a tool. Both sites share their directions."""
        tcp, hand_rotation = self._robot.site_pose("grasp_tcp")
        mount, _ = self._robot.site_pose("tool_mount")
        offset = hand_rotation.T @ (mount - tcp)
        return tool_m - tool_rotation @ offset, tool_rotation

    def _move_above(
        self, hover_m: np.ndarray, rotation: np.ndarray, limits: ArmLimits, rng: np.random.Generator
    ) -> None:
        solution = self._mover.solver.solve_goal(hover_m, rotation, self._mover.arm_rad)
        if solution is None:
            raise MotionFailed("dock out of reach")
        self._mover.move_free(solution.arm_positions_rad, limits, rng)

    def _error_in_hand(self, tool: str) -> tuple[float, float]:
        mount, mount_rotation = self._robot.site_pose("tool_mount")
        position, rotation = self._robot.object_pose(tool)
        cosine = (np.trace(mount_rotation.T @ rotation) - 1) / 2
        return float(np.linalg.norm(position - mount)), float(np.arccos(np.clip(cosine, -1.0, 1.0)))
