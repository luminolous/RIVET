"""Inverse kinematics: arm joint positions that bring `grasp_tcp` to a target pose."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import mink
import mujoco
import numpy as np
from numpy.typing import ArrayLike

from rivet.sim import ARM_JOINTS, MODELS_DIR

TCP_SITE = "grasp_tcp"


def downward_rotation(roll_rad: float) -> np.ndarray:
    """Rotation matrix of a hand that points straight down, turned about the vertical.

    Zero roll matches the hand in the `ready` keyframe.
    """
    c, s = math.cos(roll_rad), math.sin(roll_rad)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


@dataclass(frozen=True)
class IkSolution:
    arm_positions_rad: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    attempts: int
    """Number of starting poses tried. 1 means the solution was found from the given start."""


class IkSolver:
    """Solves for the arm on its own copy of the robot, so the simulation is not touched.

    Collisions are not checked.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        """Take the settings from `configs/ik.yaml`."""
        self._config = config
        model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "rivet.xml"))
        # Bending the elbow one way only rules out the mirrored arm pose with a low elbow.
        model.jnt_range[model.joint("elbow_pitch").id, 0] = config["min_elbow_pitch_rad"]
        self._configuration = mink.Configuration(model)
        self._site_id = model.site(TCP_SITE).id
        # Every joint of the robot model is a hinge, so positions and speeds share their addresses.
        self._arm = np.array([model.joint(name).qposadr[0] for name in ARM_JOINTS])

        self._preferred = model.key(config["preferred_keyframe"]).qpos.copy()
        # Six pose errors leave one free motion of the seven arm joints: the elbow swings around
        # the shoulder-wrist line. Weighting one joint is enough to choose its position.
        # The fingers do not affect the pose; their weight only keeps the problem well defined.
        posture_cost = np.ones(model.nv)
        posture_cost[self._arm] = 0.0
        posture_cost[model.joint("upper_arm_roll").dofadr[0]] = config["posture_cost"]
        posture_task = mink.PostureTask(model, cost=posture_cost, gain=config["posture_gain"])
        posture_task.set_target(self._preferred)

        self._frame_task = mink.FrameTask(
            TCP_SITE,
            "site",
            position_cost=config["position_cost"],
            orientation_cost=config["orientation_cost"],
            lm_damping=config["lm_damping"],
        )
        self._tasks = [self._frame_task, posture_task]
        self._limit = mink.ConfigurationLimit(
            model, min_distance_from_limits=config["joint_limit_margin_rad"]
        )

    def solve(self, position_m: ArrayLike, rotation: ArrayLike, start_rad: ArrayLike) -> IkSolution | None:
        """Find arm positions for a `grasp_tcp` pose in the world frame.

        The search begins at `start_rad`, normally the current arm pose, so nearby targets
        give nearby solutions. Returns None if no starting pose leads to the target.
        """
        position = np.asarray(position_m, dtype=float)
        rotation = np.asarray(rotation, dtype=float)
        start = np.asarray(start_rad, dtype=float)
        if position.shape != (3,) or rotation.shape != (3, 3) or start.shape != (len(ARM_JOINTS),):
            raise ValueError(
                "expected a position of shape (3,), a rotation of shape (3, 3) and "
                f"{len(ARM_JOINTS)} start positions, got {position.shape}, {rotation.shape}, {start.shape}"
            )
        if not all(np.isfinite(values).all() for values in (position, rotation, start)):
            raise ValueError("the target pose and the start positions must be finite")
        self._frame_task.set_target(
            mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rotation), position)
        )
        for attempt, arm in enumerate(self._starting_poses(start, position), start=1):
            solution = self._solve_from(arm, position, attempt)
            if solution is not None:
                return solution
        return None

    def _starting_poses(self, start: np.ndarray, position: np.ndarray) -> Iterator[np.ndarray]:
        yield start
        # Retries begin in the preferred pose, turned toward the target. Zero yaw faces +Y.
        for wrist_roll in self._config["retry_wrist_roll_rad"]:
            arm = self._preferred[self._arm].copy()
            arm[ARM_JOINTS.index("shoulder_yaw")] = math.atan2(-position[0], position[1])
            arm[ARM_JOINTS.index("wrist_roll")] = wrist_roll
            yield arm

    def _solve_from(self, arm: np.ndarray, position: np.ndarray, attempt: int) -> IkSolution | None:
        config = self._config
        q = self._preferred.copy()
        q[self._arm] = arm
        self._configuration.update(np.clip(q, self._limit.lower, self._limit.upper))
        for _ in range(config["max_iterations"]):
            try:
                # With dt = 1 the returned velocity is the joint step itself.
                step = mink.solve_ik(
                    self._configuration,
                    self._tasks,
                    dt=1.0,
                    solver="daqp",
                    damping=config["damping"],
                    limits=[self._limit],
                )
            except mink.NoSolutionFound:
                return None
            largest = np.abs(step).max()
            if largest > config["max_step_rad"]:
                step *= config["max_step_rad"] / largest
            self._configuration.integrate_inplace(step, 1.0)
            if largest < config["settled_step_rad"]:
                break

        tcp = self._configuration.data.site_xpos[self._site_id]
        position_error = float(np.linalg.norm(tcp - position))
        orientation_error = float(np.linalg.norm(self._frame_task.compute_error(self._configuration)[3:]))
        if (
            position_error > config["position_tolerance_m"]
            or orientation_error > config["orientation_tolerance_rad"]
        ):
            return None
        return IkSolution(self._configuration.q[self._arm], position_error, orientation_error, attempt)
