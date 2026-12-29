"""Robot wrapper: loads a scene, reads robot state and sends joint targets.

Arm vectors follow the order of `ARM_JOINTS`, hand vectors the order of `HAND_JOINTS`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import ArrayLike

# The models live outside the package, so RIVET must be installed in editable mode.
MODELS_DIR = Path(__file__).resolve().parents[3] / "models"

ARM_JOINTS = (
    "shoulder_yaw",
    "shoulder_pitch",
    "upper_arm_roll",
    "elbow_pitch",
    "forearm_roll",
    "wrist_pitch",
    "wrist_roll",
)
HAND_JOINTS = (
    "finger_a_proximal_joint",
    "finger_a_distal_joint",
    "finger_b_proximal_joint",
    "finger_b_distal_joint",
    "finger_c_proximal_joint",
    "finger_c_distal_joint",
)

TOOLS = ("tool_suction", "tool_magnet")
_TOUCH_SENSORS = ("finger_a_touch", "finger_b_touch", "finger_c_touch")

# Accepts targets that miss a limit only through floating-point rounding.
_LIMIT_TOLERANCE_RAD = 1e-6

# Where objects stand after a reset, until they are moved: two rows with room for the longest object.
_OBJECT_SLOTS_M = [(x / 10, 0.5) for x in range(-7, 8, 2)] + [(x / 10, 0.3) for x in (-7, -5, -3, 3, 5, 7)]


class _JointGroup:
    """Addresses of a set of joints and their actuators in the MuJoCo arrays."""

    def __init__(self, model: mujoco.MjModel, joints: Sequence[str]) -> None:
        self.names = tuple(joints)
        joint_ids = [model.joint(name).id for name in joints]
        # Finger actuators are named like their joints, without the "_joint" suffix.
        actuator_ids = [model.actuator(name.removesuffix("_joint")).id for name in joints]
        self.qpos = model.jnt_qposadr[joint_ids]
        self.qvel = model.jnt_dofadr[joint_ids]
        self.ctrl = model.actuator_ctrladr[actuator_ids]
        self.limits_rad = model.jnt_range[joint_ids].copy()
        # A position servo that also damps speed trails a moving target by this time.
        servo_damping = -model.actuator_biasprm[actuator_ids, 2] + model.dof_damping[self.qvel]
        self.servo_delay_s = servo_damping / model.actuator_gainprm[actuator_ids, 0]

    def validated(self, positions_rad: ArrayLike) -> np.ndarray:
        """Return the positions as an array, or raise if the shape or a value is invalid."""
        positions = np.asarray(positions_rad, dtype=float)
        if positions.shape != (len(self.names),):
            raise ValueError(f"expected {len(self.names)} joint positions, got shape {positions.shape}")
        lower, upper = self.limits_rad.T
        # Written so that NaN also counts as outside the limits.
        inside = (positions >= lower - _LIMIT_TOLERANCE_RAD) & (positions <= upper + _LIMIT_TOLERANCE_RAD)
        if not inside.all():
            details = ", ".join(
                f"{name}={value:.4f} rad (range {low:.4f} to {high:.4f})"
                for name, value, low, high, ok in zip(self.names, positions, lower, upper, inside)
                if not ok
            )
            raise ValueError(f"joint position outside its limits: {details}")
        return np.clip(positions, lower, upper)


@lru_cache(maxsize=1)
def _keyframes() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Arm and hand positions of every keyframe in the robot model.

    They are read from the robot file because scenes add joints of their own,
    which changes the layout of the full state vector.
    """
    model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "rivet.xml"))
    arm = _JointGroup(model, ARM_JOINTS)
    hand = _JointGroup(model, HAND_JOINTS)
    return {
        model.key(k).name: (model.key_qpos[k, arm.qpos].copy(), model.key_qpos[k, hand.qpos].copy())
        for k in range(model.nkey)
    }


class Robot:
    """RIVET in a MuJoCo scene."""

    def __init__(self, scene: str | Path = "scenes/bench.xml", objects: Sequence[str] = ()) -> None:
        """Load a scene and add objects from `models/objects/` to it, by name.

        Relative scene paths start at the `models/` folder of the repository. After every reset
        the objects are spread over the bench; use `set_object_pose` to move them.
        """
        if len(objects) > len(_OBJECT_SLOTS_M):
            raise ValueError(f"at most {len(_OBJECT_SLOTS_M)} objects fit, got {len(objects)}")
        spec = mujoco.MjSpec.from_file(str(MODELS_DIR / scene))
        for name, (x, y) in zip(objects, _OBJECT_SLOTS_M):
            item = mujoco.MjSpec.from_file(str(MODELS_DIR / "objects" / f"{name}.xml"))
            spec.attach(item, prefix="", frame=spec.worldbody.add_frame(pos=[x, y, 0.0]))
        for tool in TOOLS:
            if spec.body(tool) is not None:
                for name in objects:
                    self._add_attachment(spec, tool, name)
        self.model = spec.compile()
        self.objects = tuple(objects)
        self.data = mujoco.MjData(self.model)
        self._arm = _JointGroup(self.model, ARM_JOINTS)
        self._hand = _JointGroup(self.model, HAND_JOINTS)
        self.reset()

    @staticmethod
    def _add_attachment(spec: mujoco.MjSpec, tool: str, name: str) -> None:
        """Add an open weld that can later hold an object at the end of a tool."""
        weld = spec.add_equality()
        weld.name = f"attach_{tool}_{name}"
        weld.type = mujoco.mjtEq.mjEQ_WELD
        weld.objtype = mujoco.mjtObj.mjOBJ_BODY
        weld.name1, weld.name2 = tool, name
        weld.active = False
        # As stiff as the tool locks in models/scenes/bench.xml, because small objects are light.
        weld.solref = [0.004, 1.0]
        weld.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    @property
    def arm_limits_rad(self) -> np.ndarray:
        """Lower and upper arm joint limits, shape (7, 2)."""
        return self._arm.limits_rad.copy()

    @property
    def hand_limits_rad(self) -> np.ndarray:
        """Lower and upper finger joint limits, shape (6, 2)."""
        return self._hand.limits_rad.copy()

    @property
    def arm_positions_rad(self) -> np.ndarray:
        return self.data.qpos[self._arm.qpos]

    @property
    def arm_speeds_rad_s(self) -> np.ndarray:
        return self.data.qvel[self._arm.qvel]

    @property
    def hand_positions_rad(self) -> np.ndarray:
        return self.data.qpos[self._hand.qpos]

    @property
    def hand_speeds_rad_s(self) -> np.ndarray:
        return self.data.qvel[self._hand.qvel]

    @property
    def arm_targets_rad(self) -> np.ndarray:
        return self.data.ctrl[self._arm.ctrl]

    @property
    def hand_targets_rad(self) -> np.ndarray:
        return self.data.ctrl[self._hand.ctrl]

    @property
    def finger_touch_n(self) -> np.ndarray:
        """Contact force on the pads of finger a, b and c."""
        return np.array([self.data.sensor(name).data[0] for name in _TOUCH_SENSORS])

    def set_arm_targets(self, positions_rad: ArrayLike, speeds_rad_s: ArrayLike | None = None) -> None:
        """Send arm joint targets. Raises ValueError outside the joint limits.

        Give the planned joint speeds to make up for the servo delay: each target is then moved
        ahead by speed times delay, but never past a joint limit. `arm_targets_rad` returns the
        moved targets.

        Speed is not limited here; callers must send a smooth sequence of targets.
        """
        targets = self._arm.validated(positions_rad)
        if speeds_rad_s is not None:
            speeds = np.asarray(speeds_rad_s, dtype=float)
            if speeds.shape != targets.shape or not np.isfinite(speeds).all():
                raise ValueError(f"expected {len(targets)} finite joint speeds, got {speeds}")
            targets = np.clip(targets + speeds * self._arm.servo_delay_s, *self._arm.limits_rad.T)
        self.data.ctrl[self._arm.ctrl] = targets

    def set_hand_targets(self, positions_rad: ArrayLike) -> None:
        """Send finger joint targets. Raises ValueError outside the joint limits."""
        self.data.ctrl[self._hand.ctrl] = self._hand.validated(positions_rad)

    def reset(self, keyframe: str = "ready") -> None:
        """Reset the whole scene and place the robot at rest in a keyframe of `rivet.xml`."""
        keyframes = _keyframes()
        if keyframe not in keyframes:
            raise KeyError(f"unknown keyframe {keyframe!r}; available: {sorted(keyframes)}")
        arm, hand = keyframes[keyframe]
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._arm.qpos] = arm
        self.data.qpos[self._hand.qpos] = hand
        self.set_arm_targets(arm)
        self.set_hand_targets(hand)
        mujoco.mj_forward(self.model, self.data)

    def site_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """World position (m) and 3x3 rotation matrix of a site, such as `grasp_tcp`.

        After `step`, the pose is one physics step older than the joint positions.
        """
        site = self.data.site(name)
        return site.xpos.copy(), site.xmat.reshape(3, 3).copy()

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """World position (m) and 3x3 rotation matrix of an object.

        The origin is on the bench under the middle of the object while it is in its start pose.
        """
        pose = self.data.joint(f"{name}_free").qpos
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, pose[3:])
        return pose[:3].copy(), rotation.reshape(3, 3)

    def set_object_pose(self, name: str, position_m: ArrayLike, yaw_rad: float = 0.0) -> None:
        """Place an object at rest in its start pose, turned about the vertical. Contacts are not checked."""
        joint = self.data.joint(f"{name}_free")
        joint.qpos[:3] = position_m
        joint.qpos[3:] = [math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2)]
        joint.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_tool_lock(self, tool: str, locked: bool) -> None:
        """Lock a tool to the hand, or let it go. The lock pulls the tool to `tool_mount`.

        The robot does not check whether the fingers hold the tool; `ToolChanger` does.
        """
        self.data.eq_active[self.model.equality(f"hold_{tool}").id] = locked

    def tool_is_locked(self, tool: str) -> bool:
        return bool(self.data.eq_active[self.model.equality(f"hold_{tool}").id])

    def attach_object(self, tool: str, name: str) -> None:
        """Fix an object to a tool where it is now. Stands in for vacuum or magnetic force.

        The robot does not check whether the tool can hold the object; `can_attach` does.
        """
        weld = self.model.equality(f"attach_{tool}_{name}").id
        position, rotation = self.object_pose(tool)
        object_position, _ = self.object_pose(name)
        inverse, turn = np.empty(4), np.empty(4)
        mujoco.mju_negQuat(inverse, self.data.joint(f"{tool}_free").qpos[3:])
        mujoco.mju_mulQuat(turn, inverse, self.data.joint(f"{name}_free").qpos[3:])
        # A weld between bodies stores an anchor on the second body and the pose of that body in the first.
        self.model.eq_data[weld, :3] = 0.0
        self.model.eq_data[weld, 3:6] = rotation.T @ (object_position - position)
        self.model.eq_data[weld, 6:10] = turn
        self.data.eq_active[weld] = True

    def detach_object(self, tool: str, name: str) -> None:
        self.data.eq_active[self.model.equality(f"attach_{tool}_{name}").id] = False

    def object_is_attached(self, tool: str, name: str) -> bool:
        return bool(self.data.eq_active[self.model.equality(f"attach_{tool}_{name}").id])

    def step(self, count: int = 1) -> None:
        """Advance the simulation by a number of physics steps."""
        mujoco.mj_step(self.model, self.data, nstep=count)
