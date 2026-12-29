"""Bench objects: their properties and random start poses."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from rivet.sim.robot import Robot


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
    upright: bool
    """True if it can tip over and must still stand after being placed."""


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
    evenly over the placement band, and the whole object stays on the bench. Other objects are
    not considered.
    """
    bench = robot.model.geom("bench_top")
    margin = float(np.hypot(*item.size_m[:2])) / 2
    lower = bench.pos[:2] - bench.size[:2] + margin
    upper = bench.pos[:2] + bench.size[:2] - margin
    near, far = placement["radius_range_m"]
    while True:
        # The square root spreads the points evenly over the area instead of over the radius.
        radius = math.sqrt(rng.uniform(near**2, far**2))
        angle = rng.uniform(-math.pi, math.pi)
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        if lower[0] <= x <= upper[0] and lower[1] <= y <= upper[1]:
            return np.array([x, y, 0.0]), float(rng.uniform(-math.pi, math.pi))
