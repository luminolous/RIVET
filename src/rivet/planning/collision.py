"""Collision checks for arm poses and straight joint moves."""

from __future__ import annotations

import copy
from collections.abc import Mapping

import mujoco
import numpy as np

from rivet.sim import ARM_JOINTS, Robot


class CollisionChecker:
    """Checks arm poses on a private copy of the scene, so the simulation is not touched.

    The fingers and all objects stay where they were when `update_scene` was last called.
    A pose is free if the robot does not touch itself and keeps `clearance_m` from everything
    else. A held object counts as an obstacle.
    """

    def __init__(
        self,
        robot: Robot,
        clearance_m: float,
        joint_reach_m: Mapping[str, float],
        max_motion_per_check_m: float,
    ) -> None:
        self._model = copy.copy(robot.model)
        self._data = mujoco.MjData(self._model)
        self.joint_reach_m = np.array([joint_reach_m[name] for name in ARM_JOINTS])
        self._max_motion_m = max_motion_per_check_m
        self._arm = np.array([self._model.joint(name).qposadr[0] for name in ARM_JOINTS])
        root = self._model.body_rootid[self._model.geom_bodyid]
        self._is_robot = root == self._model.body("base").id
        # MuJoCo reports a contact once the gap is smaller than the summed margins of both geoms.
        self._model.geom_margin[:] = np.where(self._is_robot, 0.0, clearance_m)
        self.update_scene(robot)

    def update_scene(self, robot: Robot) -> None:
        """Copy the finger and object positions from the simulation."""
        self._data.qpos[:] = robot.data.qpos

    def is_free(self, arm_positions_rad: np.ndarray) -> bool:
        return self._robot_contacts(arm_positions_rad).size == 0

    def nearest_distance_m(self, arm_positions_rad: np.ndarray) -> float:
        """Gap between the robot and its nearest contact partner; infinite beyond the clearance.

        Negative values are penetration.
        """
        return float(min(self._robot_contacts(arm_positions_rad), default=np.inf))

    def move_is_free(self, start_rad: np.ndarray, goal_rad: np.ndarray) -> bool:
        """Check a straight joint move, including both ends.

        The poses are close enough that no point of the robot moves further than
        `max_motion_per_check_m` between two checks.
        """
        motion_m = np.abs(goal_rad - start_rad) @ self.joint_reach_m
        count = max(1, int(np.ceil(motion_m / self._max_motion_m)))
        # The ends come first, because they are the likeliest to be blocked.
        fractions = np.linspace(0.0, 1.0, count + 1)
        fractions[1:] = fractions[:0:-1]
        return all(self.is_free(start_rad + (goal_rad - start_rad) * f) for f in fractions)

    def _robot_contacts(self, arm_positions_rad: np.ndarray) -> np.ndarray:
        """Distances of all contacts that involve the robot."""
        self._data.qpos[self._arm] = arm_positions_rad
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)
        mujoco.mj_collision(self._model, self._data)
        if self._data.ncon == 0:
            return np.empty(0)
        involved = self._is_robot[self._data.contact.geom].any(axis=1)
        return self._data.contact.dist[involved]
