"""Splits a command into moves of one object each, from what the cameras, joints and fingers report.

The rules are those of the classical controller: the nearest object that is not in its place yet goes
first, and it gets the first free slot there. Where the places and slots are is given by
`configs/tasks.yaml`. Where the objects are is not given; it comes from the images.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from rivet.data import DemonstrationDataset
from rivet.policy.images import Findings, ObjectFinder
from rivet.policy.tracker import ObjectTracker, look
from rivet.tasks import TaskLayout, load_layout
from rivet.tasks.places import HAND_OVER_ZONE


@dataclass(frozen=True)
class Goal:
    """One object to move, and where it goes."""

    kind: str
    place: str
    slot: np.ndarray
    """x and y (m) and turn (rad) of the slot in the world."""


class MovePlanner:
    """Chooses the next object and its slot, and notices when a move is over."""

    def __init__(self, config: Mapping[str, Any], tasks: Mapping[str, Any]) -> None:
        """`config` is the content of `configs/finder.yaml`, `tasks` of `configs/tasks.yaml`."""
        self._config = config["moves"]
        self._layout: TaskLayout = load_layout(tasks)
        self._slot_radius_m = tasks["run"]["slot_radius_m"]
        self._taken = []
        area, margin = tasks["scenes"]["area_m"], self._config["area_margin_m"]
        self._low, self._high = np.array([area["x"], area["y"]]).T + [[-margin], [margin]]
        self.start("tidy", None, None)

    def start(self, task: str, kind: str | None, place: str | None, resume: bool = False) -> None:
        """Begin with a new command. Tidy names no place, and a kind only if just this kind is to be tidied.

        With `resume`, the scene is still the same, and the slots that were filled before stay filled. Only the
        hand-over zone is free again, because the user takes the objects from there.
        """
        self._single = task == "fetch"
        self._kinds = [kind] if kind else list(self._layout.homes)
        self._place = place
        zone = self._layout.places[HAND_OVER_ZONE]
        self._taken: list[np.ndarray] = [slot for slot in self._taken if not zone.contains(slot[:2])] if resume else []
        self._several = False
        self._postponed: list[np.ndarray] = []
        self.chosen_spot = np.zeros(2)
        self._begin_move()

    def _begin_move(self) -> None:
        self._held_steps = 0
        self._search_steps = 0
        self._released: tuple[float, np.ndarray] | None = None
        self._empty_steps = 0

    def goal(self, kind: str) -> Goal:
        """Where the next object of a kind goes: the first slot that this planner has not filled."""
        place = self._place or self._layout.homes[kind]
        slots = [np.array([*position[:2], yaw]) for position, yaw in self._layout.slots(kind, place)]
        free = [s for s in slots if all(np.linalg.norm(s[:2] - t[:2]) > self._slot_radius_m for t in self._taken)]
        return Goal(kind, place, (free or slots)[0])

    def fill(self, goal: Goal) -> None:
        """Remember that an object lies in a slot now."""
        self._taken.append(goal.slot)
        self._postponed = []

    def choose(
        self,
        tracker: ObjectTracker,
        observation: Mapping[str, np.ndarray],
        findings: Mapping[str, Findings],
        row: int = 0,
    ) -> Goal | None:
        """Pick the nearest object that is not in its place yet, and let the tracker follow it.

        Returns None if the images show no such object. If a fetch command names a kind that is there once, there
        is nothing to choose, and the tracker may change its mind about where it is. Of several copies, the
        nearest one is fetched, and then the command is done.
        """
        if self._single and not self._several:
            self._several = len(tracker.candidates(observation, findings, self._kinds, row)) > 1
        if self._several and self._taken_in_place():
            return None
        if self._single and not self._several:
            self._begin_move()
            tracker.start(self._kinds[0])
            return self.goal(self._kinds[0])
        hand = tracker.hand_position_m(observation)[:2]
        waiting = []
        for kind, spot, confidence in tracker.candidates(observation, findings, self._kinds, row):
            target = self._layout.places[self._place or self._layout.homes[kind]]
            on_bench = (spot >= self._low).all() and (spot <= self._high).all()
            if on_bench and not target.contains(spot):
                unsure = confidence < self._config["min_confidence"]
                later = any(np.linalg.norm(spot - p) < self._config["same_spot_m"] for p in self._postponed)
                order = (later, unsure, -confidence if unsure else float(np.linalg.norm(spot - hand)))
                waiting.append((order, kind, spot))
        if not waiting:
            return None
        _, kind, spot = min(waiting, key=lambda entry: entry[0])
        self._begin_move()
        self.chosen_spot = spot
        tracker.start(kind, spot)
        return self.goal(kind)

    def guess(self, tracker: ObjectTracker) -> Goal:
        """For the first move if the images show no object at all: look for the first kind of the command."""
        self._begin_move()
        tracker.start(self._kinds[0])
        return self.goal(self._kinds[0])

    def is_over(self, tracker: ObjectTracker, observation: Mapping[str, np.ndarray]) -> bool:
        """Call once per step after the tracker. True once the hand let go of the object and moved away.

        Also true if the chosen copy was never where it seemed to be, or if the hand did not get hold of the
        object. The object then waits until another one was moved.
        """
        height = float(tracker.hand_position_m(observation)[2])
        if tracker.is_holding:
            self._held_steps += 1
            self._released, self._empty_steps = None, 0
            self._last_height, self._last_place = height, tracker.position_m.copy()
            return False
        if self._held_steps < self._config["min_held_steps"]:
            self._search_steps += 1
            if self._search_steps >= self._config["max_search_steps"]:
                self._postponed.append(tracker.position_m[:2].copy())
                return True
            return (self._several or not self._single) and tracker.unseen_steps >= self._config["max_unseen_steps"]
        if self._released is None:
            self._released = self._last_height, self._last_place
        self._empty_steps += 1
        rise = height - self._released[0]
        return rise >= self._config["rise_m"] or self._empty_steps >= self._config["max_empty_steps"]

    def _taken_in_place(self) -> bool:
        return any(self._layout.places[self._place].contains(slot[:2]) for slot in self._taken)

    def finish(self, goal: Goal) -> None:
        """Call when the command is done. The last object may lie in its slot before `is_over` says so."""
        if self._held_steps:
            self.fill(goal)

    def close(self, goal: Goal) -> None:
        """After `is_over`: the slot is filled if the object was let go inside its place."""
        if self._released is not None and self._layout.places[goal.place].contains(self._released[1]):
            self.fill(goal)
        self._begin_move()


@dataclass(frozen=True)
class TrackedMove:
    """What the images say about one recorded move."""

    estimates: np.ndarray
    """`Estimate.row` for every step."""
    slot: np.ndarray
    """x, y and turn of the slot."""
    chosen: Goal | None
    follows_recording: bool
    """Whether the same object was chosen as in the recording. Other moves must not be learned from."""


def track_moves(
    data: DemonstrationDataset,
    finders: Mapping[str, ObjectFinder],
    config: Mapping[str, Any],
    observation: Mapping[str, Any],
    tasks: Mapping[str, Any],
    seeds: Collection[int] | None = None,
) -> dict[str, TrackedMove]:
    """Go through all recorded moves with the images and robot state only, like in a live scene.

    Exact poses are used once per move and only to compare: did the images lead to the recorded object?
    `data` needs both cameras and exact poses. `config`, `observation` and `tasks` are the contents of
    `configs/finder.yaml`, `configs/observation.yaml` and `configs/tasks.yaml`. With `seeds`,
    only these scenes are done.
    """
    tracker, planner = ObjectTracker(config, observation), MovePlanner(config, tasks)
    moves, begin, scene = {}, 0, None
    for episode, name in enumerate(data.names):
        info = data.infos[episode]
        first, begin = begin, begin + data.length(episode)
        if seeds is not None and info["seed"] not in seeds:
            continue
        steps = [data[i] for i in range(first, begin)]
        findings = look(finders, {camera: np.stack([step[camera] for step in steps]) for camera in finders})
        if info["seed"] != scene:
            scene = info["seed"]
            planner.start(info["task"], info["command_kind"] or None, info["command_place"] or None)
        chosen = planner.choose(tracker, steps[0], findings)
        exact = steps[0]["object_poses"][list(info["objects"]).index(info["object"])][:2]
        near = chosen is not None and (
            info["task"] == "fetch" or np.linalg.norm(planner.chosen_spot - exact) < config["tracker"]["follow_m"]
        )
        rows = [tracker.update(step, findings, row).row() for row, step in enumerate(steps)]
        done = planner.goal(info["kind"])
        moves[name] = TrackedMove(np.stack(rows), done.slot, chosen, bool(near and chosen.kind == info["kind"]))
        planner.fill(done)
    return moves
