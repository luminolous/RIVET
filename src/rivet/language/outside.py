"""Sentences from a table that somebody else wrote, and how they are spread over test scenes."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rivet.language.sentences import normalized
from rivet.tasks import TASKS, Command, TaskLayout
from rivet.tasks.places import HAND_OVER_ZONE

COLUMNS = ("id", "sentence", "task", "object", "place")
_REFUSE = {"", "none", "refuse", "refused", "reject", "no command"}
_EVERYTHING = {"", "none", "all", "everything"}


@dataclass(frozen=True)
class OutsideSentence:
    """One row of the table."""

    number: str
    text: str
    command: Command | None
    """What the author meant; None if the robot must refuse the sentence."""


def read_table(text: str, language: Mapping[str, Any], layout: TaskLayout) -> list[OutsideSentence]:
    """Read a table with the columns `COLUMNS`. `language` is the content of `configs/language.yaml`.

    A backslash at the end of a line, left over from copying out of a chat window, is ignored. Raises ValueError with
    all rows whose labels are unknown. Nothing is guessed.
    """
    lines = [line.removesuffix("\\") for line in text.removeprefix("\ufeff").splitlines()]
    reader = csv.DictReader(lines)
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError(f"expected the columns {COLUMNS}, found {reader.fieldnames}")
    kinds = {_plain(kind): kind for kind in layout.homes}
    for kind, entry in language["objects"].items():
        kinds.update({_plain(form): kind for name in entry["usual"] for form in name})
    places = {_plain(place): place for place in layout.bins}
    places.update({place.split("_")[0]: place for place in layout.bins})  # left and right
    for place, entry in language["bins"].items():
        places.update({_plain(name): place for name in entry["usual"]})

    sentences, unknown = [], []
    for row in reader:
        task, kind, place = (_plain(row[name] or "") for name in ("task", "object", "place"))
        command = None
        if task == "fetch" and kind in kinds:
            command = Command("fetch", kinds[kind], HAND_OVER_ZONE)
        elif task == "sort" and kinds.get(kind) in layout.sortable and place in places:
            command = Command("sort", kinds[kind], places[place])
        elif task == "tidy" and (kind in _EVERYTHING or kind in kinds):
            command = Command("tidy", kinds.get(kind))
        elif task not in _REFUSE:
            unknown.append(f"row {row['id']}: task {row['task']!r}, object {row['object']!r}, place {row['place']!r}")
        sentences.append(OutsideSentence(row["id"], row["sentence"].strip(), command))
    if unknown:
        raise ValueError("unknown labels:\n" + "\n".join(unknown))
    return sentences


def count_groups(sentences: Sequence[OutsideSentence]) -> dict[str, int]:
    """Number of sentences per task, and of those to refuse."""
    tasks = [s.command.task if s.command else "refuse" for s in sentences]
    return {name: tasks.count(name) for name in (*TASKS, "refuse")}


def spread(sentences: Sequence[OutsideSentence], task: str, count: int) -> list[OutsideSentence]:
    """The sentence of each of `count` scenes of a task. They take turns in the order of the table."""
    group = [s for s in sentences if s.command is not None and s.command.task == task]
    if not group:
        raise ValueError(f"no sentence for {task}")
    return [group[i % len(group)] for i in range(count)]


def find_cause(intended: Command, understood: Command | None, motion_cause: str) -> str:
    """Why a scene failed. If the sentence was not understood, this is the cause, whatever the motion did."""
    if understood is None:
        return "sentence refused"
    if understood != intended:
        return "sentence misread"
    return motion_cause


def _plain(label: str) -> str:
    return normalized(label.replace("_", " "))
