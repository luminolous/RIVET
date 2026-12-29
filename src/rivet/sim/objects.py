"""Bench objects: their properties and random start poses."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from rivet.sim.robot import Robot

_TRIES_PER_OBJECT = 200
_TRIES_PER_LAYOUT = 50


@dataclass(frozen=True)
class BenchObject:
    """One object from `configs/objects.yaml`."""

    name: str
    held_back: bool
    """True for objects that are only used in final tests, never for tuning or training."""
    grasp: str
    """Usual grasp: `tripod`, `wrap`, `magnet` or `suction`."""
    size_m: np.ndarray
    """Contact shape along x, y and z in its start pose."""
    mass_kg: float
    steel: bool
    """True if the magnet tool can hold it."""
    upright: bool
    """True if it can tip over and must still stand after being placed."""

    @property
    def footprint_radius_m(self) -> float:
        """Radius of a circle on the bench that covers the object at any turn about the vertical."""
        return float(np.hypot(*self.size_m[:2])) / 2


def load_objects(config: Mapping[str, Any]) -> dict[str, BenchObject]:
    """Read all objects from the content of `configs/objects.yaml`, by name."""
    objects = {}
    for name, entry in config["objects"].items():
        if entry["set"] not in ("training", "held_back"):
            raise ValueError(f"{name}: unknown set {entry['set']!r}")
        objects[name] = BenchObject(
            name=name,
            held_back=entry["set"] == "held_back",
            grasp=entry["grasp"],
            size_m=np.array(entry["size_m"], dtype=float),
            mass_kg=entry["mass_kg"],
            steel=entry["steel"],
            upright=entry["upright"],
        )
    return objects


def sample_start_pose(
    item: BenchObject, robot: Robot, placement: Mapping[str, Any], rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Random bench position (m) and turn about the vertical (rad) for one object.

    `placement` is the section of the same name in `configs/objects.yaml`. Positions are spread
    evenly over the placement band. The whole object stays on the bench and at least `dock_gap_m`
    away from the tool dock, if the scene has one. Other objects are not considered.
    """
    bench = robot.model.geom("bench_top")
    margin = item.footprint_radius_m
    lower = bench.pos[:2] - bench.size[:2] + margin
    upper = bench.pos[:2] + bench.size[:2] - margin
    dock = _dock_outline(robot)
    near, far = placement["radius_range_m"]
    while True:
        # The square root spreads the points evenly over the area instead of over the radius.
        radius = math.sqrt(rng.uniform(near**2, far**2))
        angle = rng.uniform(-math.pi, math.pi)
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        if lower[0] <= x <= upper[0] and lower[1] <= y <= upper[1]:
            if dock is not None:
                outside = np.maximum(0.0, np.maximum(dock[0] - (x, y), (x, y) - dock[1]))
                if np.hypot(*outside) < margin + placement["dock_gap_m"]:
                    continue
            return np.array([x, y, 0.0]), float(rng.uniform(-math.pi, math.pi))


def _dock_outline(robot: Robot) -> tuple[np.ndarray, np.ndarray] | None:
    """Lowest and highest x and y of the tool dock, or None if the scene has no dock."""
    model = robot.model
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool_dock") < 0:
        return None
    body = model.body("tool_dock")
    geoms = model.geom_bodyid == body.id
    centres, halves = model.geom_pos[geoms, :2] + body.pos[:2], model.geom_size[geoms, :2]
    return (centres - halves).min(axis=0), (centres + halves).max(axis=0)


def sample_layout(
    items: Iterable[BenchObject], robot: Robot, placement: Mapping[str, Any], rng: np.random.Generator
) -> dict[str, tuple[np.ndarray, float]]:
    """Random start poses for several objects at once, by name, at least `min_gap_m` apart.

    The gap is kept between circles around the objects, so long objects are often further apart.
    Raises RuntimeError if the objects do not fit in the placement band.
    """
    # The largest objects go first, while there is still room for them.
    ordered = sorted(items, key=lambda item: item.footprint_radius_m, reverse=True)
    for _ in range(_TRIES_PER_LAYOUT):
        layout = {}
        placed: list[tuple[np.ndarray, float]] = []
        for item in ordered:
            for _ in range(_TRIES_PER_OBJECT):
                position, yaw = sample_start_pose(item, robot, placement, rng)
                needed = item.footprint_radius_m + placement["min_gap_m"]
                if all(np.linalg.norm(position - other) >= needed + radius for other, radius in placed):
                    layout[item.name] = position, yaw
                    placed.append((position, item.footprint_radius_m))
                    break
            else:
                break  # no room left; start again with an empty bench
        if len(layout) == len(ordered):
            return layout
    raise RuntimeError(f"no room for {len(ordered)} objects in the placement band")
