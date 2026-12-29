"""Rules for when the suction cup or the magnet may hold an object."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from rivet.sim import BenchObject, Robot

_RIM_POINTS = 12
_RAY_START_M = 0.005  # the rays start this far inside the cup, above parts that stick up under the rim


@dataclass(frozen=True)
class Attachment:
    """How a tool holds one object, from `configs/grasping.yaml`."""

    tool: str
    point_m: np.ndarray
    """Point in the object frame that the tool goes to, on the top surface."""


def load_attachments(config: Mapping[str, Any]) -> dict[str, Attachment]:
    """Read the tool grasps from the content of `configs/grasping.yaml`, by object name."""
    return {
        name: Attachment(entry["tool"], np.array(entry["point_m"], dtype=float))
        for name, entry in config["attachments"].items()
    }


def why_not_attached(robot: Robot, tool: str, item: BenchObject, config: Mapping[str, Any]) -> str | None:
    """Return None if the tool can hold the object right now, otherwise the reason.

    `config` is the `attach` section of `configs/grasping.yaml`. The rules replace the physics of
    vacuum and magnetism: the suction cup needs a flat surface under its whole rim, and the magnet
    needs to touch steel.
    """
    if tool == "tool_magnet":
        if not item.steel:
            return "object is not steel"
        return None if _touches(robot, "tool_magnet_body_col", item.name) else "magnet does not touch"
    if not _touches(robot, "tool_suction_cup_col", item.name):
        return "cup does not touch"
    gaps = _rim_gaps(robot, item.name)
    if gaps is None or gaps.max() > config["max_rim_gap_m"]:
        return "cup rim is not covered"
    diameter = 2 * robot.model.geom("tool_suction_cup_col").size[0]
    if math.atan2(gaps.max() - gaps.min(), diameter) > config["max_tilt_rad"]:
        return "cup is tilted"
    return None


def _touches(robot: Robot, geom: str, name: str) -> bool:
    geoms = robot.data.contact.geom[: robot.data.ncon]
    touching = (geoms == robot.model.geom(geom).id).any(axis=1)
    of_object = robot.model.geom_bodyid[geoms] == robot.model.body(name).id
    return bool((touching & of_object.any(axis=1)).any())


def _rim_gaps(robot: Robot, name: str) -> np.ndarray | None:
    """Distance from the cup rim to the object at points around the rim, or None if one misses it."""
    centre, rotation = robot.site_pose("tool_suction_tcp")
    radius = robot.model.geom("tool_suction_cup_col").size[0]
    body = robot.model.body(name).id
    direction = rotation[:, 2]
    hit = np.empty(1, dtype=np.int32)
    gaps = []
    for angle in np.arange(_RIM_POINTS) * 2 * math.pi / _RIM_POINTS:
        rim = centre + rotation @ [radius * math.cos(angle), radius * math.sin(angle), -_RAY_START_M]
        distance = mujoco.mj_ray(
            robot.model, robot.data, rim, direction, None, True, robot.model.body("tool_suction").id, hit
        )
        if distance < 0 or robot.model.geom_bodyid[hit[0]] != body:
            return None
        gaps.append(distance - _RAY_START_M)
    return np.array(gaps)
