"""Runs arm and finger motion in the simulation for picking and placing."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from rivet.control import ArmLimits, IkSolver, LineTrajectory, PathTrajectory, plan_line
from rivet.grasping.hand import HandController, HandState
from rivet.planning import PathPlanner
from rivet.sim import ARM_JOINTS, Robot


class Stopped(Exception):
    """Raised when `on_step` asks to stop."""


class MotionFailed(Exception):
    """Raised when a motion cannot be planned or finished. The message says why."""


class Trajectory(Protocol):
    duration_s: float

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


_LINE_CHECKS = 9  # poses per straight line that are checked for neighbours
_LEAN_CHECKS = 21  # poses per direct move that are checked for a leaning hand
_WRIST_ROLLS_RAD = (0.0, 2.0944, -2.0944)  # further starts of the search for a place pose

HandPose = tuple[np.ndarray, np.ndarray]
"""Position and rotation of `grasp_tcp`."""


@dataclass(frozen=True)
class Approach:
    """A hover pose and the straight line down from there to the end pose."""

    length_m: float
    hover_arm_rad: np.ndarray
    hover_m: np.ndarray
    end_m: np.ndarray
    rotation: np.ndarray
    line: LineTrajectory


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
        self._line_gap_m = configs["planning"]["line_gap_m"]
        self.max_carry_tilt_rad = configs["planning"]["max_carry_tilt_rad"]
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

    def choose(
        self, name: str, options: Iterable[tuple[HandPose, HandPose]], lengths_m: Sequence[float]
    ) -> tuple[Approach, Approach]:
        """Choose the pair of pick and place poses for an object that moves the joints least.

        Both must be in reach, and the hand must fit between the neighbours of the object with the
        present finger opening. Each approach uses the first of `lengths_m` that works. Call
        `planner.checker.update_scene` before. Raises `MotionFailed` if there is no such pair.

        Pairs that keep the hand upright on the direct way from pick to place are preferred, because
        an object can slide out of a leaning hand.
        """
        pick_found = False
        pairs = []
        for (pick_end, pick_rotation), (place_end, place_rotation) in options:
            pick = self._approach(name, pick_end, pick_rotation, lengths_m, self.arm_rad)
            if pick is None:
                continue
            pick_found = True
            for from_arm in self._starts_for_place(pick.hover_arm_rad):
                place = self._approach(name, place_end, place_rotation, lengths_m, from_arm)
                if place is None:
                    break  # solve_goal tries all wrist angles itself, so other starts do not help
                leans = self._leans(pick.hover_arm_rad, place.hover_arm_rad)
                moved = np.abs(pick.hover_arm_rad - self.arm_rad).max()
                carried = np.abs(place.hover_arm_rad - pick.hover_arm_rad).max()
                pairs.append((leans, moved + carried, pick, place))
                if not leans:
                    break
        if not pairs:
            raise MotionFailed("goal out of reach or blocked" if pick_found else "start out of reach or blocked")
        return min(pairs, key=lambda pair: pair[:2])[2:]

    @staticmethod
    def _starts_for_place(pick_arm_rad: np.ndarray) -> list[np.ndarray]:
        """Arm poses to search the place pose from. The wrist can flip over from the first one."""
        starts = [pick_arm_rad]
        for roll in _WRIST_ROLLS_RAD:
            start = pick_arm_rad.copy()
            start[ARM_JOINTS.index("wrist_roll")] = roll
            starts.append(start)
        return starts

    def _leans(self, start_rad: np.ndarray, goal_rad: np.ndarray) -> bool:
        """True if the hand leans too far to carry something on the direct way between two poses."""
        return any(
            self.planner.checker.hand_tilt_rad(start_rad + share * (goal_rad - start_rad))
            > self.max_carry_tilt_rad
            for share in np.linspace(0.0, 1.0, _LEAN_CHECKS)
        )

    def _approach(
        self,
        name: str,
        end: np.ndarray,
        rotation: np.ndarray,
        lengths_m: Sequence[float],
        from_arm: np.ndarray,
    ) -> Approach | None:
        for length in lengths_m:
            hover = end + [0.0, 0.0, length]
            solution = self.solver.solve_goal(hover, rotation, from_arm)
            if solution is None or not self.planner.checker.is_free(solution.arm_positions_rad):
                continue
            arm = solution.arm_positions_rad
            line = self.line(arm, hover, end, rotation, self.free_limits)
            if line is None:
                continue
            poses = [line.sample(t)[0] for t in np.linspace(line.duration_s, 0.0, _LINE_CHECKS)]
            if self.planner.checker.hand_line_is_free(poses, name, self._line_gap_m):
                return Approach(length, arm, hover, end, rotation, line)
        return None

    def halt(self) -> None:
        """Stop the arm where its targets are now, for example after a trajectory was interrupted."""
        self.arm_rad = self.robot.arm_targets_rad
        self.robot.set_arm_targets(self.arm_rad)
        for _ in range(round(self._config["settle_time_s"] / self.robot.model.opt.timestep)):
            self.step()

    def lift(self, lengths_m: Sequence[float]) -> bool:
        """Raise the hand straight up by the first length that is in reach. The arm must be at rest."""
        begin, rotation = self.robot.site_pose("grasp_tcp")
        for length in lengths_m:
            line = self.line(self.arm_rad, begin, begin + [0.0, 0.0, length], rotation, self.free_limits)
            if line is not None:
                self.follow(line)
                return True
        return False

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
