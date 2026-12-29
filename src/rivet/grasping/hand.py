"""Opens and closes the fingers with touch feedback, and watches a held object."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

import mujoco
import numpy as np

from rivet.sim import HAND_JOINTS, MODELS_DIR, Robot

_FINGERS = ("a", "b", "c")


class HandState(Enum):
    OPENING = "opening"
    OPEN = "open"
    CLOSING = "closing"
    SQUEEZING = "squeezing"
    HOLDING = "holding"
    """All pads touched the object and the fingers press on it."""
    MISSED = "missed"
    """The fingers closed without every pad touching something."""
    LOST = "lost"
    """The object was held, but no pad touches it any more."""


class HandController:
    """Moves the fingers with parallel pads. Call `update` once before every physics step.

    While closing, each finger stops as soon as its own pad touches, so the first finger does not
    push the object away while the others are still coming. All fingers then press together.
    """

    def __init__(self, robot: Robot, config: Mapping[str, Any]) -> None:
        """Take the settings from the `hand` section of `configs/grasping.yaml`."""
        self._robot = robot
        self._config = config
        self._timestep_s = robot.model.opt.timestep
        self._angles_rad, self._radii_m = self._pad_radii(robot.hand_limits_rad)
        self._closed_rad = self.angle_for(config["closed_radius_m"])
        # One angle per finger: the distal joint always gets the negative of the proximal one.
        self._targets = robot.hand_targets_rad[::2].copy()
        self._goals = self._targets.copy()
        self._squeeze_rad = 0.0
        self._untouched_s = 0.0
        self.state = HandState.OPEN

    @staticmethod
    def _pad_radii(limits_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distance of the pad surface from the hand axis over the proximal angle, from the model."""
        model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "rivet.xml"))
        data = mujoco.MjData(model)
        lowest = max(limits_rad[0, 0], -limits_rad[1, 1])
        angles = np.linspace(lowest, np.radians(27.0), 100)  # the pads meet at about 27.9 deg
        radii = []
        for angle in angles:
            for name, value in zip(HAND_JOINTS, (angle, -angle) * 3):
                data.joint(name).qpos = value
            mujoco.mj_kinematics(model, data)
            tcp = data.site("grasp_tcp")
            offset = tcp.xmat.reshape(3, 3).T @ (data.site("finger_a_pad_center").xpos - tcp.xpos)
            radii.append(np.hypot(*offset[:2]))
        return angles, np.array(radii)

    @property
    def max_radius_m(self) -> float:
        """Largest distance of the pads from the hand axis with parallel pads."""
        return float(self._radii_m[0])

    @property
    def all_touching(self) -> bool:
        """True if every pad touches something right now."""
        return bool((self._robot.finger_touch_n >= self._config["touch_threshold_n"]).all())

    def angle_for(self, pad_radius_m: float) -> float:
        """Proximal angle that puts the pads at a distance from the hand axis. Raises ValueError."""
        if not self._radii_m[-1] <= pad_radius_m <= self._radii_m[0]:
            raise ValueError(
                f"pad radius {1000 * pad_radius_m:.1f} mm is outside "
                f"{1000 * self._radii_m[-1]:.1f} to {1000 * self._radii_m[0]:.1f} mm"
            )
        return float(np.interp(-pad_radius_m, -self._radii_m, self._angles_rad))

    def joint_positions(self, pad_radius_m: float) -> np.ndarray:
        """The six finger joint positions for parallel pads at a distance from the hand axis."""
        angle = self.angle_for(pad_radius_m)
        return np.array([angle, -angle] * len(_FINGERS))

    def open(self, pad_radius_m: float) -> None:
        """Start moving the pads to a distance from the hand axis."""
        self._goals = np.full(len(_FINGERS), self.angle_for(pad_radius_m))
        self.state = HandState.OPENING

    def close(self, squeeze_rad: float) -> None:
        """Start closing until every pad touches, then press on by `squeeze_rad`."""
        self._goals = np.full(len(_FINGERS), self._closed_rad)
        self._squeeze_rad = squeeze_rad
        self.state = HandState.CLOSING

    def update(self) -> HandState:
        """Read the touch sensors and send the next finger targets."""
        touching = self._robot.finger_touch_n >= self._config["touch_threshold_n"]
        if self.state is HandState.CLOSING:
            # A finger that loses contact again, because the object moved, goes on closing.
            self._goals = np.where(touching, self._targets, self._closed_rad)
            if touching.all():
                self._goals = self._targets + self._squeeze_rad
                self.state = HandState.SQUEEZING
        elif self.state in (HandState.SQUEEZING, HandState.HOLDING):
            self._untouched_s = 0.0 if touching.any() else self._untouched_s + self._timestep_s
            if self._untouched_s > self._config["lost_after_s"]:
                self.state = HandState.LOST

        speed = self._config["speed_rad_s"][
            "opening" if self.state is HandState.OPENING else "closing"
        ]
        step = speed * self._timestep_s
        self._targets += np.clip(self._goals - self._targets, -step, step)
        if np.abs(self._goals - self._targets).max() < 1e-9:
            if self.state is HandState.OPENING:
                self.state = HandState.OPEN
            elif self.state is HandState.CLOSING:
                self.state = HandState.MISSED
            elif self.state is HandState.SQUEEZING:
                self.state = HandState.HOLDING
        # The distal joint opens as the proximal one closes, which keeps the pads parallel.
        joints = np.column_stack([self._targets, -self._targets]).ravel()
        self._robot.set_hand_targets(np.clip(joints, *self._robot.hand_limits_rad.T))
        return self.state


class ObjectHold:
    """Measures how far an object has moved in the hand since the hold began.

    It reads the exact object pose, so only the classical controller and tests may use it.
    """

    def __init__(self, robot: Robot, name: str) -> None:
        self._robot = robot
        self._name = name
        self._start_position, self._start_rotation = self._in_hand()

    def _in_hand(self) -> tuple[np.ndarray, np.ndarray]:
        # Site poses are one step old after `step`, so they are taken from current kinematics.
        mujoco.mj_kinematics(self._robot.model, self._robot.data)
        hand_position, hand_rotation = self._robot.site_pose("grasp_tcp")
        position, rotation = self._robot.object_pose(self._name)
        return hand_rotation.T @ (position - hand_position), hand_rotation.T @ rotation

    def slip_m(self) -> float:
        """Distance the object's origin has moved relative to the hand."""
        return float(np.linalg.norm(self._in_hand()[0] - self._start_position))

    def turn_rad(self) -> float:
        """Angle the object has turned relative to the hand."""
        change = self._start_rotation.T @ self._in_hand()[1]
        return float(np.arccos(np.clip((np.trace(change) - 1) / 2, -1.0, 1.0)))
