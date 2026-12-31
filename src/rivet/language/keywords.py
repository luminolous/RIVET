"""Reads a command from single words. A simple method to compare the trained reader with."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rivet.language.sentences import normalized
from rivet.tasks import Command, TaskLayout
from rivet.tasks.places import HAND_OVER_ZONE


class KeywordMatcher:
    """Looks for the names of objects and a few other words. The longest name counts, so a screwdriver is no screw."""

    def __init__(self, words: Mapping[str, Sequence[str]], language: Mapping[str, Any], layout: TaskLayout) -> None:
        """`words` is the section `keywords` of `configs/reader.yaml`, `language` the content of `language.yaml`."""
        self._words = words
        self._sortable = set(layout.sortable)
        names = {
            normalized(form): kind
            for kind, entry in language["objects"].items()
            for name in entry["usual"]
            for form in name
        }
        self._names = sorted(names.items(), key=lambda item: -len(item[0]))

    def read(self, text: str) -> Command | None:
        """The command, or None if the words do not give a clear one."""
        rest = f" {normalized(text)} "
        kinds = []
        for name, kind in self._names:
            if f" {name} " in rest:
                kinds.append(kind)
                rest = rest.replace(f" {name} ", " ")
        found = {group: any(f" {word} " in rest for word in words) for group, words in self._words.items()}
        if found["refuse"] or len(set(kinds)) > 1:
            return None
        if not kinds:
            return Command("tidy") if found["tidy"] and not found["sort"] else None
        if found["sort"]:
            clear = found["left"] != found["right"] and kinds[0] in self._sortable
            return Command("sort", kinds[0], "left_bin" if found["left"] else "right_bin") if clear else None
        if found["tidy"]:
            return Command("tidy", kinds[0])
        return Command("fetch", kinds[0], HAND_OVER_ZONE) if found["fetch"] else None
