"""Pose of the hand for given arm joint positions."""

from __future__ import annotations

import mujoco
import numpy as np
from numpy.typing import ArrayLike

from rivet.sim import ARM_JOINTS, MODELS_DIR


class HandKinematics:
    """Computes `grasp_tcp` on its own copy of the robot."""

    def __init__(self) -> None:
        self._model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "rivet.xml"))
        self._data = mujoco.MjData(self._model)
        self._site = self._model.site("grasp_tcp").id
        self._qpos = [self._model.joint(name).qposadr[0] for name in ARM_JOINTS]
        self._dofs = [self._model.joint(name).dofadr[0] for name in ARM_JOINTS]

    def pose(self, arm_positions_rad: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Position (m) and 3x3 rotation matrix in the world."""
        self._data.qpos[self._qpos] = arm_positions_rad
        mujoco.mj_kinematics(self._model, self._data)
        return self._data.site_xpos[self._site].copy(), self._data.site_xmat[self._site].reshape(3, 3).copy()

    def jacobian(self, arm_positions_rad: ArrayLike) -> np.ndarray:
        """How position (first three rows) and rotation change with each joint, both in the world."""
        self.pose(arm_positions_rad)
        mujoco.mj_comPos(self._model, self._data)
        linear, angular = np.zeros((3, self._model.nv)), np.zeros((3, self._model.nv))
        mujoco.mj_jacSite(self._model, self._data, linear, angular, self._site)
        return np.vstack([linear, angular])[:, self._dofs]
