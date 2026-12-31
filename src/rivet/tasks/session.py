"""What is where when several commands follow each other in one scene."""

from __future__ import annotations

from collections.abc import Collection, Mapping

import numpy as np

from rivet.tasks.places import HAND_OVER_ZONE, TaskLayout
from rivet.tasks.scenes import Command

USER_SPOTS = [(side * x, 0.53, np.pi / 2) for x in (0.36, 0.46, 0.56, 0.66, 0.76) for side in (1, -1)]
"""x, y (m) and turn (rad) where objects lie that the user has taken: along the user's edge, out of reach."""


class CannotDo(Exception):
    """A command that was understood, but not for the bench as it is now. The text says why."""


class Session:
    """Keeps the books between commands: what the user has taken, and what is put away.

    It decides from exact poses whether a command makes sense. The policy is not told any of this.
    """

    def __init__(self, layout: TaskLayout, kinds: Mapping[str, str]) -> None:
        """`kinds` gives the kind of every object by its name."""
        self._layout = layout
        self._kinds = dict(kinds)
        self.taken: list[str] = []
        """Objects that the user has taken from the hand-over zone, in this order."""

    def prepare(
        self, command: Command, positions_m: Mapping[str, np.ndarray]
    ) -> tuple[dict[str, str], dict[str, tuple[float, float, float]]]:
        """Get ready for a command. `positions_m` is where every object is now.

        Returns the objects that the command is about to deal with, by name with their kinds, and new spots
        for those that the user takes away first. Raises CannotDo if there is nothing the robot could do.
        """
        places = {name: self._place_of(positions_m[name]) for name in self._kinds if name not in self.taken}
        open_objects = [name for name, place in places.items() if place in (None, HAND_OVER_ZONE)]
        self._check(command, places, open_objects)
        moves = {}
        if command.task == "fetch":
            for name in [name for name in open_objects if places[name] == HAND_OVER_ZONE]:
                moves[name] = USER_SPOTS[len(self.taken)]
                self.taken.append(name)
                open_objects.remove(name)
        return {name: self._kinds[name] for name in open_objects}, moves

    def _place_of(self, position_m: np.ndarray) -> str | None:
        return next((name for name, place in self._layout.places.items() if place.contains(position_m[:2])), None)

    def _check(self, command: Command, places: Mapping[str, str | None], open_objects: Collection[str]) -> None:
        if command.kind is None:
            if not open_objects:
                raise CannotDo("everything is put away already")
            return
        name = command.kind.replace("_", " ")
        waiting = [n for n in open_objects if self._kinds[n] == command.kind]
        if command.task == "fetch":
            if waiting and all(places[n] == HAND_OVER_ZONE for n in waiting):
                raise CannotDo(f"the {name} is in the hand-over zone already")
        if waiting:
            return
        away = {place for n, place in places.items() if self._kinds[n] == command.kind}
        goal = command.place or self._layout.homes[command.kind]
        if away == {goal}:
            raise CannotDo(f"the {name} is there already")
        if away:
            where = " and the ".join(sorted(away)).replace("_", " ")
            raise CannotDo(f"the {name} is put away in the {where}, and I cannot pick it up from there")
        if any(self._kinds[n] == command.kind for n in self.taken):
            raise CannotDo(f"you have the {name} already")
        raise CannotDo(f"no {name} on the bench")
