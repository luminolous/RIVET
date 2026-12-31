"""Random task scenes: a command and objects at random places in the work area."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from rivet.grasping import Grasp
from rivet.sim import BenchObject
from rivet.tasks.places import HAND_OVER_ZONE, Place, Slot, TaskLayout

TASKS = ("fetch", "sort", "tidy")
MODES = ("some", "all")

_TRIES_PER_OBJECT = 200
_TRIES_PER_SCENE = 100


@dataclass(frozen=True)
class Command:
    """What the robot has to do, such as sort, `screw`, `left_bin`."""

    task: str
    kind: str | None = None
    """Kind of object to fetch, sort or tidy; None to tidy everything."""
    place: str | None = None
    """Where the named objects go; None for tidy, which brings objects home."""


@dataclass(frozen=True)
class TaskScene:
    """A command and the start poses of all objects."""

    command: Command
    kinds: dict[str, str]
    """Kind of each object by its name, ready for `Robot(scene, objects=...)`."""
    starts: dict[str, Slot]


def sample_scene(
    task: str,
    layout: TaskLayout,
    items: Mapping[str, BenchObject],
    grasps: Mapping[str, Grasp],
    config: Mapping[str, Any],
    rng: np.random.Generator,
    mode: str = "some",
    command: Command | None = None,
) -> TaskScene:
    """Draw a random scene for one task.

    `items` are the objects that may appear, `grasps` tells where they are held, and `config` is the
    `scenes` section of `configs/tasks.yaml`. Mode `some` draws a few objects, some with copies.
    Mode `all` puts one of each on the bench. In a fetch scene the named object appears once and the hand-over zone is
    free. In a sort scene, all copies of the named kind must be sorted and the others stay.

    With `command`, this command is used instead of a random one, and the object that it names is on the bench.
    """
    if command is not None and command.task != task:
        raise ValueError(f"{command} is no command for {task}")
    if command is not None and command.kind is not None and command.kind not in items:
        raise ValueError(f"unknown object {command.kind!r}")
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; available: {TASKS}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; available: {MODES}")
    if mode == "all":
        count, copies = len(items), dict.fromkeys(items, 1)
    else:
        low, high = config["object_count"]
        count = int(rng.integers(low, high + 1))
        copies = {kind: config["max_copies"].get(kind, 1) for kind in items}

    if task == "tidy" and (command is None or command.kind is None):
        command = Command(task)
        drawn = _draw([kind for kind in items for _ in range(copies[kind])], count, rng)
    else:
        if command is None:
            named = str(rng.choice([kind for kind in items if task == "fetch" or kind in layout.sortable]))
        else:
            named = command.kind
        wanted = int(rng.integers(1, copies[named] + 1)) if task != "fetch" else 1
        if command is None:
            command = Command(task, named, str(rng.choice(layout.bins)) if task == "sort" else HAND_OVER_ZONE)
        others = [kind for kind in items if kind != named for _ in range(copies[kind])]
        drawn = [named] * wanted + _draw(others, count - wanted, rng)

    kinds = _name(drawn)
    keep_free = layout.places[HAND_OVER_ZONE] if task == "fetch" else None
    objects = {name: items[kind] for name, kind in kinds.items()}
    grasp_points = {name: grasps[kind].point_m[:2] for name, kind in kinds.items()}
    starts = _sample_starts(objects, grasp_points, config, keep_free, mode == "all", rng)
    return TaskScene(command, kinds, starts)


def _draw(pool: list[str], count: int, rng: np.random.Generator) -> list[str]:
    return [pool[i] for i in rng.choice(len(pool), count, replace=False)]


def _name(drawn: list[str]) -> dict[str, str]:
    """Name each object after its kind, with a number if the kind appears more than once."""
    names = {}
    for kind in dict.fromkeys(drawn):
        total = drawn.count(kind)
        names.update({kind if total == 1 else f"{kind}_{i}": kind for i in range(1, total + 1)})
    return names


def _sample_starts(
    items: Mapping[str, BenchObject],
    grasp_points: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    keep_free: Place | None,
    dense: bool,
    rng: np.random.Generator,
) -> dict[str, Slot]:
    """Random poses with a gap between all objects. `dense` keeps it between outlines, not circles."""
    lower = np.array([config["area_m"]["x"][0], config["area_m"]["y"][0]])
    upper = np.array([config["area_m"]["x"][1], config["area_m"]["y"][1]])
    near, far = config["radius_range_m"]
    gap = config["min_gap_m"]

    def in_reach(point: np.ndarray, yaw: float, grasp_point: np.ndarray) -> bool:
        c, s = math.cos(yaw), math.sin(yaw)
        held = point + [c * grasp_point[0] - s * grasp_point[1], s * grasp_point[0] + c * grasp_point[1]]
        return all(near <= np.hypot(*p) <= far for p in (point, held))

    zone = None if keep_free is None else _outline(keep_free.centre_m, 0.0, keep_free.size_m)

    def is_free(name: str, point: np.ndarray, yaw: float) -> bool:
        radius = items[name].footprint_radius_m
        outline = _outline(point, yaw, items[name].size_m[:2])
        if zone is not None and _distance_m(outline, zone) < gap:
            return False
        for other, (position, other_yaw) in starts.items():
            distance = np.hypot(*(point - position[:2])) - radius - items[other].footprint_radius_m
            if dense and distance < gap:  # the circles are too close, but the outlines may not be
                other_outline = _outline(position[:2], other_yaw, items[other].size_m[:2])
                distance = _distance_m(outline, other_outline)
            if distance < gap:
                return False
        return True

    # The largest objects go first, while there is still room for them.
    ordered = sorted(items, key=lambda name: items[name].footprint_radius_m, reverse=True)
    for _ in range(_TRIES_PER_SCENE):
        starts: dict[str, Slot] = {}
        for name in ordered:
            radius = items[name].footprint_radius_m
            for _ in range(_TRIES_PER_OBJECT):
                point = rng.uniform(lower + radius, upper - radius)
                yaw = float(rng.uniform(-math.pi, math.pi))
                if in_reach(point, yaw, grasp_points[name]) and is_free(name, point, yaw):
                    starts[name] = np.array([*point, 0.0]), yaw
                    break
            else:
                break  # no room left; start again with an empty area
        if len(starts) == len(ordered):
            return {name: starts[name] for name in items}
    raise RuntimeError(f"no room for {len(ordered)} objects in the work area")


def _outline(centre: np.ndarray, yaw: float, size: np.ndarray) -> np.ndarray:
    """Corners of a turned rectangle, in order around it."""
    c, s = math.cos(yaw), math.sin(yaw)
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * np.asarray(size) / 2
    return centre + corners @ np.array([[c, s], [-s, c]])


def _distance_m(first: np.ndarray, second: np.ndarray) -> float:
    """Gap between two rectangles given by their corners; zero if they overlap."""
    nearest, apart = math.inf, False
    for corners, others in ((first, second), (second, first)):
        for begin, end in zip(corners, np.roll(corners, -1, axis=0)):
            edge = (end - begin) / np.linalg.norm(end - begin)
            outward = (others - begin) @ [edge[1], -edge[0]]
            apart |= bool((outward > 0).all())  # this edge separates the two
            along = np.clip((others - begin) @ edge, 0.0, np.linalg.norm(end - begin))
            nearest = min(nearest, np.linalg.norm(others - begin - along[:, None] * edge, axis=1).min())
    return float(nearest) if apart else 0.0
