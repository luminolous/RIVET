"""Bins, tool rack, shelf and hand-over zone, and where objects go inside them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

HAND_OVER_ZONE = "hand_over_zone"

Slot = tuple[np.ndarray, float]
"""Object position on the bench (m) and turn about the vertical (rad), both in the world frame."""


@dataclass(frozen=True)
class Place:
    """A rectangular area on the bench."""

    name: str
    centre_m: np.ndarray
    size_m: np.ndarray

    def contains(self, position_m: np.ndarray, margin_m: float = 0.0) -> bool:
        """True if a point lies inside, at least `margin_m` from the edge. Only x and y count."""
        offset = np.abs(np.asarray(position_m, dtype=float)[:2] - self.centre_m)
        return bool((offset <= self.size_m / 2 - margin_m).all())


@dataclass(frozen=True)
class TaskLayout:
    """All places, and the home and slots of every kind of object."""

    places: dict[str, Place]
    bins: tuple[str, ...]
    homes: dict[str, str]
    relative_slots: dict[str, np.ndarray]
    """Slots by kind of object as rows of x, y and yaw, relative to the centre of the place."""

    @property
    def sortable(self) -> tuple[str, ...]:
        """Kinds of objects that can be sorted into a bin."""
        return tuple(kind for kind, home in self.homes.items() if home in self.bins)

    def slots(self, kind: str, place: str) -> list[Slot]:
        """All slots for one kind of object in a place.

        Raises ValueError if this kind does not belong there. Bins take every sortable kind, and
        the hand-over zone takes every object, in its middle.
        """
        centre = self.places[place].centre_m
        if place == HAND_OVER_ZONE:
            return [(np.array([*centre, 0.0]), 0.0)]
        if place != self.homes[kind] and not (place in self.bins and kind in self.sortable):
            raise ValueError(f"{kind} has no slot in {place}")
        return [(np.array([*(centre + (x, y)), 0.0]), float(yaw)) for x, y, yaw in self.relative_slots[kind]]


def load_layout(config: Mapping[str, Any]) -> TaskLayout:
    """Read the places and slots from the content of `configs/tasks.yaml`."""
    places = {
        name: Place(name, np.array(entry["centre_m"], dtype=float), np.array(entry["size_m"], dtype=float))
        for name, entry in config["places"].items()
    }
    homes = {kind: entry["home"] for kind, entry in config["objects"].items()}
    unknown = ({*config["bins"], *homes.values(), HAND_OVER_ZONE}) - set(places)
    if unknown:
        raise ValueError(f"unknown places: {sorted(unknown)}")
    slots = {kind: np.array(entry["slots"], dtype=float) for kind, entry in config["objects"].items()}
    return TaskLayout(places, tuple(config["bins"]), homes, slots)
