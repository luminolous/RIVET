"""How each object is held with the fingers, and where the hand goes for it."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from rivet.control import downward_rotation

PAD_ROUNDING_M = 0.004  # radius of the rounded pads in models/rivet.xml


@dataclass(frozen=True)
class Grasp:
    """Finger grasp of one object, from `configs/grasping.yaml`."""

    point_m: np.ndarray
    """Middle of the grasped part in the object frame. Its z is the height of `grasp_tcp`."""
    round: bool
    """True if the pads close around the object. False if `finger_a` presses against the other two."""
    width_m: float
    """Size of the grasped part between the pads."""
    clearance_m: float
    """Free space per pad while the hand is open."""
    squeeze_rad: float
    """How far the finger targets move on after contact. The servos turn this into force."""

    @property
    def contact_radius_m(self) -> float:
        """Distance from the hand axis to the pads when they touch the object."""
        if self.round:
            return self.width_m / 2
        # `finger_a` reaches r across. The other two stand 60 deg off, so their rounded pads reach
        # (r + rounding) / 2 - rounding. Together that is the width.
        return (self.width_m + PAD_ROUNDING_M / 2) / 1.5

    @property
    def open_radius_m(self) -> float:
        return self.contact_radius_m + self.clearance_m


def load_grasps(config: Mapping[str, Any]) -> dict[str, Grasp]:
    """Read the finger grasps from the content of `configs/grasping.yaml`, by object name."""
    grasps = {}
    for name, entry in config["grasps"].items():
        preset = {**config["presets"][entry["preset"]], **entry}
        grasps[name] = Grasp(
            point_m=np.array(preset["point_m"], dtype=float),
            round=preset["round"],
            width_m=preset["width_m"],
            clearance_m=preset["clearance_m"],
            squeeze_rad=preset["squeeze_rad"],
        )
    return grasps


def grasp_pose(
    grasp: Grasp, object_position_m: ArrayLike, object_yaw_rad: float, turn_rad: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """`grasp_tcp` position and rotation that hold an object standing in its start pose.

    `turn_rad` turns the hand about the vertical, relative to the object. Any turn works for a
    round grasp. The others only allow 0 and pi, which put `finger_a` on the -y or +y side.
    """
    if not grasp.round and not math.isclose(math.sin(turn_rad), 0.0, abs_tol=1e-9):
        raise ValueError("a grasp between two sides only allows a turn of 0 or pi")
    rotation = downward_rotation(object_yaw_rad + turn_rad)
    c, s = math.cos(object_yaw_rad), math.sin(object_yaw_rad)
    x, y, z = grasp.point_m
    position = np.asarray(object_position_m, dtype=float) + [c * x - s * y, s * x + c * y, z]
    if not grasp.round:
        # `finger_a` reaches further than the other two, so the middle is off the hand axis.
        off_axis = grasp.contact_radius_m - grasp.width_m / 2
        position = position - off_axis * rotation[:, 1]
    return position, rotation
