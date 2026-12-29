"""Picks an object from the bench with the fingers and places it somewhere else."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike

from rivet.control import ArmLimits, IkSolver, LineTrajectory, PathTrajectory, plan_line
from rivet.grasping.grasps import Grasp, grasp_pose
from rivet.grasping.hand import HandController, HandState, ObjectHold
from rivet.planning import PathPlanner
from rivet.sim import Robot


@dataclass(frozen=True)
class PickPlaceResult:
    success: bool
    """True if every step was carried out. Where the object came to rest is not judged here."""
    reason: str
    """`placed`, or why the attempt ended."""
    slip_m: float = 0.0
    """Largest distance the object moved in the hand while it was carried."""


class Stopped(Exception):
    """Raised when `on_step` asks to stop."""


class _Failed(Exception):
    pass


class _Trajectory(Protocol):
    duration_s: float

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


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

    def __init__(
        self,
        robot: Robot,
        solver: IkSolver,
        planner: PathPlanner,
        limits: ArmLimits,
        configs: Mapping[str, Mapping[str, Any]],
        on_step: Callable[[], bool] = lambda: True,
    ) -> None:
        """`configs` holds the content of `grasping.yaml`, `motion.yaml` and `planning.yaml` by name.

        `on_step` is called after every physics step, for example to update a viewer or record
        data. If it returns False, `run` raises `Stopped`.
        """
        self._robot = robot
        self._solver = solver
        self._planner = planner
        self._config = configs["grasping"]["pick_place"]
        self._line_config = configs["motion"]["line"]
        self._smoothing_time_s = configs["planning"]["smoothing_time_s"]
        self._free_limits = limits.scaled(configs["planning"]["limit_share"])
        self._carry_limits = limits.scaled(self._config["carry_share"])
        self._on_step = on_step
        self._hand_config = configs["grasping"]["hand"]
        self._hand = HandController(robot, self._hand_config)
        self._arm = robot.arm_targets_rad
        self._hold: ObjectHold | None = None
        self._slip_m = 0.0

    def run(
        self, name: str, grasp: Grasp, goal_m: ArrayLike, goal_yaw_rad: float, rng: np.random.Generator
    ) -> PickPlaceResult:
        """Move an object in its start pose to a goal on the bench. The arm must be at rest.

        The hand ends above the released object. Failed attempts are not repeated.
        """
        self._hand = HandController(self._robot, self._hand_config)
        self._arm = self._robot.arm_targets_rad
        self._hold, self._slip_m = None, 0.0
        self._planner.checker.hold(None)
        try:
            self._run(name, grasp, np.asarray(goal_m, dtype=float), goal_yaw_rad, rng)
        except _Failed as failure:
            return PickPlaceResult(False, str(failure), self._slip_m)
        finally:
            self._planner.checker.hold(None)
        return PickPlaceResult(True, "placed", self._slip_m)

    def _run(
        self, name: str, grasp: Grasp, goal: np.ndarray, goal_yaw: float, rng: np.random.Generator
    ) -> None:
        self._hand.open(grasp.open_radius_m)
        self._wait(lambda: self._hand.state is HandState.OPEN, "fingers did not open")
        self._planner.checker.update_scene(self._robot)

        position, rotation = self._robot.object_pose(name)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        pick, place = self._choose(grasp, position, yaw, goal, goal_yaw)
        self._move_free(pick.hover_arm_rad, self._free_limits, rng)
        self._follow(pick.line)

        self._hand.close(grasp.squeeze_rad)
        self._wait(
            lambda: self._hand.state in (HandState.HOLDING, HandState.MISSED, HandState.LOST),
            "fingers did not close",
        )
        if self._hand.state is not HandState.HOLDING:
            raise _Failed("missed grasp")
        self._hold = ObjectHold(self._robot, name)
        self._follow_line(pick.end_m, pick.hover_m, pick.rotation, self._carry_limits)

        self._planner.checker.update_scene(self._robot)
        self._planner.checker.hold(name)
        self._move_free(place.hover_arm_rad, self._carry_limits, rng)

        # The object may have moved a little in the hand, so the end of the line is corrected.
        held, _ = self._robot.object_pose(name)
        hand, _ = self._robot.site_pose("grasp_tcp")
        end = goal + [0.0, 0.0, self._config["release_height_m"]] + (hand - held)
        self._follow_line(place.hover_m, end, place.rotation, self._carry_limits)
        self._hold = None
        self._hand.open(grasp.open_radius_m)
        self._wait(lambda: self._hand.state is HandState.OPEN, "fingers did not open")
        top = end + [0.0, 0.0, place.length_m]
        self._follow_line(end, top, place.rotation, self._free_limits)

    def _choose(
        self, grasp: Grasp, start: np.ndarray, start_yaw: float, goal: np.ndarray, goal_yaw: float
    ) -> tuple[_Approach, _Approach]:
        """Choose the hand turn that works at the start and the goal and moves the joints least."""
        turns = np.arange(4) * math.pi / 2 if grasp.round else (0.0, math.pi)
        pick_failed = True
        options = []
        for turn in turns:
            pick = self._approach(grasp, start, start_yaw, turn, self._arm)
            if pick is None:
                continue
            pick_failed = False
            place = self._approach(grasp, goal, goal_yaw, turn, pick.hover_arm_rad)
            if place is not None:
                moved = np.abs(pick.hover_arm_rad - self._arm).max()
                carried = np.abs(place.hover_arm_rad - pick.hover_arm_rad).max()
                options.append((moved + carried, pick, place))
        if not options:
            raise _Failed("start out of reach" if pick_failed else "goal out of reach")
        return min(options, key=lambda option: option[0])[1:]

    def _approach(
        self, grasp: Grasp, position: np.ndarray, yaw: float, turn: float, from_arm: np.ndarray
    ) -> _Approach | None:
        end, rotation = grasp_pose(grasp, position, yaw, turn)
        for length in self._config["line_lengths_m"]:
            hover = end + [0.0, 0.0, length]
            solution = self._solver.solve_goal(hover, rotation, from_arm)
            if solution is None or not self._planner.checker.is_free(solution.arm_positions_rad):
                continue
            arm = solution.arm_positions_rad
            line = plan_line(self._solver, arm, hover, end, rotation, self._free_limits, **self._line_config)
            if line is not None:
                return _Approach(length, arm, hover, end, rotation, line)
        return None

    def _move_free(self, goal_rad: np.ndarray, limits: ArmLimits, rng: np.random.Generator) -> None:
        plan = self._planner.plan(self._arm, goal_rad, rng)
        if plan is None:
            raise _Failed("no collision-free path")
        self._follow(PathTrajectory(plan.path, limits, self._smoothing_time_s))

    def _follow_line(
        self, begin: np.ndarray, end: np.ndarray, rotation: np.ndarray, limits: ArmLimits
    ) -> None:
        line = plan_line(self._solver, self._arm, begin, end, rotation, limits, **self._line_config)
        if line is None:
            raise _Failed("line out of reach")
        self._follow(line)

    def _follow(self, trajectory: _Trajectory) -> None:
        dt = self._robot.model.opt.timestep
        for i in range(1, math.ceil((trajectory.duration_s + self._config["settle_time_s"]) / dt) + 1):
            position, speed, _ = trajectory.sample(i * dt)
            self._robot.set_arm_targets(position, speed)
            self._step()
        self._arm = trajectory.sample(trajectory.duration_s)[0]

    def _wait(self, done: Callable[[], bool], failure: str) -> None:
        for _ in range(round(self._config["grasp_timeout_s"] / self._robot.model.opt.timestep)):
            if done():
                return
            self._step()
        raise _Failed(failure)

    def _step(self) -> None:
        self._hand.update()
        self._robot.step()
        if self._hold is not None:
            self._slip_m = max(self._slip_m, self._hold.slip_m())
            if self._hand.state is HandState.LOST:
                raise _Failed("dropped")
        if not self._on_step():
            raise Stopped
