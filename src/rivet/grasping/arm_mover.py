"""Runs arm and finger motion in the simulation for picking, placing and changing tools."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np

from rivet.control import ArmLimits, IkSolver, LineTrajectory, PathTrajectory, plan_line
from rivet.grasping.hand import HandController, HandState
from rivet.planning import PathPlanner
from rivet.sim import Robot


class Stopped(Exception):
    """Raised when `on_step` asks to stop."""


class MotionFailed(Exception):
    """Raised when a motion cannot be planned or finished. The message says why."""


class Trajectory(Protocol):
    duration_s: float

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


class ArmMover:
    """Moves the arm and keeps the fingers under control during every physics step."""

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
        data. If it returns False, `Stopped` is raised.
        """
        self.robot = robot
        self.solver = solver
        self.planner = planner
        self._config = configs["grasping"]["arm"]
        self._line_config = configs["motion"]["line"]
        self._smoothing_time_s = configs["planning"]["smoothing_time_s"]
        self.free_limits = limits.scaled(configs["planning"]["limit_share"])
        self.carry_limits = limits.scaled(self._config["carry_share"])
        self.on_step = on_step
        self.watch: Callable[[], None] | None = None
        """Extra check after every physics step. It may raise `MotionFailed`."""
        self._hand_config = configs["grasping"]["hand"]
        self.sync()

    def sync(self) -> None:
        """Start again from the present targets, for example after the simulation was reset."""
        self.hand = HandController(self.robot, self._hand_config)
        self.arm_rad = self.robot.arm_targets_rad
        self.watch = None

    def move_free(self, goal_rad: np.ndarray, limits: ArmLimits, rng: np.random.Generator) -> None:
        """Move to an arm pose around all obstacles."""
        if np.allclose(goal_rad, self.arm_rad, rtol=0.0, atol=1e-6):
            return
        plan = self.planner.plan(self.arm_rad, goal_rad, rng)
        if plan is None:
            raise MotionFailed("no collision-free path")
        self.follow(PathTrajectory(plan.path, limits, self._smoothing_time_s))

    def line(
        self,
        start_rad: np.ndarray,
        begin_m: np.ndarray,
        end_m: np.ndarray,
        rotation: np.ndarray,
        limits: ArmLimits,
    ) -> LineTrajectory | None:
        """Plan a straight hand line, or return None if it is out of reach."""
        return plan_line(self.solver, start_rad, begin_m, end_m, rotation, limits, **self._line_config)

    def move_line(
        self, begin_m: np.ndarray, end_m: np.ndarray, rotation: np.ndarray, limits: ArmLimits
    ) -> None:
        """Move the hand on a straight line. Collisions are not checked."""
        line = self.line(self.arm_rad, begin_m, end_m, rotation, limits)
        if line is None:
            raise MotionFailed("line out of reach")
        self.follow(line)

    def follow(self, trajectory: Trajectory) -> None:
        dt = self.robot.model.opt.timestep
        steps = math.ceil((trajectory.duration_s + self._config["settle_time_s"]) / dt)
        for i in range(1, steps + 1):
            position, speed, _ = trajectory.sample(i * dt)
            self.robot.set_arm_targets(position, speed)
            self.step()
        self.arm_rad = trajectory.sample(trajectory.duration_s)[0]

    def open_hand(self, pad_radius_m: float) -> None:
        self.hand.open(pad_radius_m)
        self._wait_for({HandState.OPEN}, "fingers did not open")

    def close_hand(self, squeeze_rad: float) -> None:
        """Close until all pads touch and press. Raises `MotionFailed` if the grasp misses."""
        self.hand.close(squeeze_rad)
        self._wait_for({HandState.HOLDING, HandState.MISSED, HandState.LOST}, "fingers did not close")
        if self.hand.state is not HandState.HOLDING:
            raise MotionFailed("missed grasp")

    def _wait_for(self, states: set[HandState], failure: str) -> None:
        for _ in range(round(self._config["finger_timeout_s"] / self.robot.model.opt.timestep)):
            if self.hand.state in states:
                return
            self.step()
        raise MotionFailed(failure)

    def step(self) -> None:
        self.hand.update()
        self.robot.step()
        if self.watch is not None:
            self.watch()
        if not self.on_step():
            raise Stopped
