"""Collision checks for arm poses and straight joint moves."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping

import mujoco
import numpy as np

from rivet.sim import ARM_JOINTS, Robot


class CollisionChecker:
    """Checks arm poses on a private copy of the scene, so the simulation is not touched.

    The fingers and all objects stay where they were when `update_scene` was last called, except
    for an object passed to `hold`, which moves with the hand. A pose is free if the robot does not
    touch itself, and the robot and the held object keep `clearance_m` from everything else.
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
        self._is_hand = np.array([self._belongs_to_hand(body) for body in self._model.geom_bodyid])
        self._clearance_m = clearance_m
        self.hold()
        self.update_scene(robot)

    def _belongs_to_hand(self, body: int) -> bool:
        hand = self._model.body("hand").id
        while body > hand:  # parents always have lower ids
            body = self._model.body_parentid[body]
        return body == hand

    def update_scene(self, robot: Robot) -> None:
        """Copy the finger and object positions from the simulation."""
        self._data.qpos[:] = robot.data.qpos

    def hold(self, name: str | None = None, max_tilt_rad: float = math.inf) -> None:
        """Let an object move with the hand from now on, or none.

        The object keeps the position in the hand that it had in the last `update_scene`. It may
        touch the hand and the fingers, but nothing else. With `max_tilt_rad`, poses where the hand
        leans further from pointing straight down are not free either.
        """
        self._max_tilt_rad = max_tilt_rad
        self._held_qpos = None
        self._is_held = np.zeros(self._model.ngeom, dtype=bool)
        self._extra_reach_m = 0.0
        if name is not None:
            address = self._model.joint(f"{name}_free").qposadr[0]
            self._held_qpos = slice(address, address + 7)
            self._is_held = self._model.geom_bodyid == self._model.body(name).id
            mujoco.mj_kinematics(self._model, self._data)
            position, rotation = self._hand_pose()
            self._held_position = rotation.T @ (self._data.qpos[address : address + 3] - position)
            inverse, self._held_quat = np.empty(4), np.empty(4)
            mujoco.mju_negQuat(inverse, self._hand_quat(rotation))
            mujoco.mju_mulQuat(self._held_quat, inverse, self._data.qpos[address + 3 : address + 7])
            # The object can stick out further than the fingertips, so it moves further per radian.
            offsets = np.linalg.norm(self._data.geom_xpos[self._is_held] - position, axis=1)
            self._extra_reach_m = float((offsets + self._model.geom_rbound[self._is_held]).max())
        # MuJoCo reports a contact once the gap is smaller than the summed margins of both geoms.
        self._model.geom_margin[:] = np.where(self._is_robot | self._is_held, 0.0, self._clearance_m)
        # Whole bodies are compared first, with margins of their own. Without them, near pairs are skipped.
        self._model.body_margin[:] = self._clearance_m

    def _hand_pose(self) -> tuple[np.ndarray, np.ndarray]:
        site = self._data.site("grasp_tcp")
        return site.xpos, site.xmat.reshape(3, 3)

    @staticmethod
    def _hand_quat(rotation: np.ndarray) -> np.ndarray:
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        return quat

    def is_free(self, arm_positions_rad: np.ndarray) -> bool:
        if self.hand_tilt_rad(arm_positions_rad) > self._max_tilt_rad:
            return False
        return self._robot_contacts(arm_positions_rad).size == 0

    def hand_tilt_rad(self, arm_positions_rad: np.ndarray) -> float:
        """Angle between the hand and straight down."""
        self._data.qpos[self._arm] = arm_positions_rad
        mujoco.mj_kinematics(self._model, self._data)
        return math.acos(np.clip(-self._hand_pose()[1][2, 2], -1.0, 1.0))

    def hand_line_is_free(self, poses_rad: Iterable[np.ndarray], target: str, gap_m: float) -> bool:
        """Check poses on a straight line down to an object or a free spot.

        The robot must keep `gap_m` from everything except the bench top, which it comes closer to on
        purpose, and the object `target`. `gap_m` can be at most the clearance of this checker.
        """
        if gap_m > self._clearance_m:
            raise ValueError("the gap must not be larger than the clearance")
        near_on_purpose = self._model.geom_bodyid == self._model.body(target).id
        near_on_purpose[self._model.geom("bench_top").id] = True
        for pose in poses_rad:
            self._robot_contacts(pose)
            contact = self._data.contact
            geoms, distances = contact.geom[: self._data.ncon], contact.dist[: self._data.ncon]
            relevant = self._is_robot[geoms].any(axis=1) & ~near_on_purpose[geoms].any(axis=1)
            if (distances[relevant] < gap_m).any():
                return False
        return True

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
        motion_m = np.abs(goal_rad - start_rad) @ (self.joint_reach_m + self._extra_reach_m)
        count = max(1, int(np.ceil(motion_m / self._max_motion_m)))
        # The ends come first, because they are the likeliest to be blocked.
        fractions = np.linspace(0.0, 1.0, count + 1)
        fractions[1:] = fractions[:0:-1]
        return all(self.is_free(start_rad + (goal_rad - start_rad) * f) for f in fractions)

    def _robot_contacts(self, arm_positions_rad: np.ndarray) -> np.ndarray:
        """Distances of all contacts that involve the robot or the held object."""
        self._data.qpos[self._arm] = arm_positions_rad
        mujoco.mj_kinematics(self._model, self._data)
        if self._held_qpos is not None:
            position, rotation = self._hand_pose()
            quat = np.empty(4)
            mujoco.mju_mulQuat(quat, self._hand_quat(rotation), self._held_quat)
            self._data.qpos[self._held_qpos] = [*(position + rotation @ self._held_position), *quat]
            mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)
        mujoco.mj_collision(self._model, self._data)
        if self._data.ncon == 0:
            return np.empty(0)
        geoms = self._data.contact.geom
        involved = (self._is_robot | self._is_held)[geoms].any(axis=1)
        in_hand = self._is_held[geoms].any(axis=1) & self._is_hand[geoms].any(axis=1)
        involved &= ~in_hand
        return self._data.contact.dist[involved]
