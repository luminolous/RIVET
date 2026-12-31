"""Builds sentences and the commands they stand for from `configs/language.yaml`."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rivet.tasks import Command, TaskLayout
from rivet.tasks.places import HAND_OVER_ZONE

PARTS = ("training", "validation", "held_back")


@dataclass(frozen=True)
class Instruction:
    """A sentence and what it asks for."""

    text: str
    command: Command | None
    """None if the robot must refuse the sentence."""
    wording: str
    """The template it was made from. Sentences with the same wording differ only in the names."""


def normalized(text: str) -> str:
    """A sentence without capitals, punctuation and extra spaces, to compare wordings."""
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split())


class SentenceBook:
    """All sentences of the three parts, which never share a wording."""

    def __init__(self, config: Mapping[str, Any], layout: TaskLayout) -> None:
        """`config` is the content of `configs/language.yaml`."""
        self._config = config
        self._kinds = list(layout.homes)
        self._sortable = list(layout.sortable)
        self._bins = list(layout.bins)
        if set(config["objects"]) != set(self._kinds) or set(config["bins"]) != set(self._bins):
            raise ValueError("configs/language.yaml must name exactly the objects and bins of configs/tasks.yaml")

    def commands(self) -> list[Command]:
        """Every command there is: fetch each kind, sort each sortable kind into each bin, tidy one kind or all."""
        fetch = [Command("fetch", kind, HAND_OVER_ZONE) for kind in self._kinds]
        sort = [Command("sort", kind, place) for kind in self._sortable for place in self._bins]
        return [*fetch, *sort, *(Command("tidy", kind) for kind in self._kinds), Command("tidy")]

    def sentences(self, part: str, without: Collection[Sequence[str]] = ()) -> list[Instruction]:
        """All sentences of a part. Those that sort a kind into a bin named in `without` are left out."""
        if part not in PARTS:
            raise ValueError(f"unknown part {part!r}; available: {PARTS}")
        left_out = {tuple(pair) for pair in without}
        found: dict[str, Instruction] = {}
        for instruction in (*self._commands(part), *self._refused(part)):
            command = instruction.command
            if command is None or (command.kind, command.place) not in left_out:
                found.setdefault(normalized(instruction.text), instruction)
        return list(found.values())

    def words(self) -> set[str]:
        """All words of the training sentences."""
        return {word for i in self.sentences("training") for word in normalized(i.text).split()}

    def name_words(self) -> set[str]:
        """All words in the usual names of objects and bins."""
        names = [form for entry in self._config["objects"].values() for name in entry["usual"] for form in name]
        names += [name for entry in self._config["bins"].values() for name in entry["usual"]]
        return {word for name in names for word in normalized(name).split() if len(word) > 2}

    def new_combinations(self) -> list[tuple[str, str]]:
        """Pairs of kind and bin for the experiment with a reader that never saw them together."""
        return [tuple(pair) for pair in self._config["new_combinations"]]

    def function_sentences(self) -> list[Instruction]:
        """Sentences that say what an object is for and never name it. For tests only."""
        return [
            Instruction(text, Command("fetch", kind, HAND_OVER_ZONE), text)
            for kind, texts in self._config["function"].items()
            for text in texts
        ]

    def contrast_pairs(self, part: str) -> list[tuple[Instruction, Instruction]]:
        """Pairs with the same wording that differ in one name: the bin, or an object with a similar name."""
        pairs = []
        for template in self._config["sort"][part]:
            for kind in self._sortable:
                one, several = self._forms(self._config["objects"][kind]["usual"][0])
                pair = []
                for place in self._bins:
                    text = self._fill(template, one, several, self._config["bins"][place]["usual"][0])
                    pair.append(Instruction(text, Command("sort", kind, place), template))
                pairs.append((pair[0], pair[1]))
        for template in self._config["fetch"][part]:
            for kinds in (("screw", "screwdriver"), ("drinking_glass", "glass_vial"), ("hex_key", "nut")):
                names = {"drinking_glass": "drinking glass", "glass_vial": "glass vial", "nut": "hex nut"}
                pair = []
                for kind in kinds:
                    name = names.get(kind, self._config["objects"][kind]["usual"][0][0])
                    text = self._fill(template, name, name)
                    pair.append(Instruction(text, Command("fetch", kind, HAND_OVER_ZONE), template))
                pairs.append((pair[0], pair[1]))
        return pairs

    def _commands(self, part: str) -> Iterator[Instruction]:
        config = self._config
        for kind in self._kinds:
            for one, several in self._names(kind, part):
                for template in config["fetch"][part]:
                    text = self._fill(template, one, several)
                    yield Instruction(text, Command("fetch", kind, HAND_OVER_ZONE), template)
                for template in config["tidy_kind"][part]:
                    yield Instruction(self._fill(template, one, several), Command("tidy", kind), template)
                for place in self._bins if kind in self._sortable else ():
                    for name in self._bin_names(place, part):
                        for template in config["sort"][part]:
                            text = self._fill(template, one, several, name)
                            yield Instruction(text, Command("sort", kind, place), template)
        for text in config["tidy"][part]:
            yield Instruction(text, Command("tidy"), text)

    def _refused(self, part: str) -> Iterator[Instruction]:
        refused = self._config["no_command"]
        for template in refused["with_thing"][part]:
            for thing in refused["things"][part]:
                yield Instruction(_with_article(template.replace("{thing}", thing)), None, template)
        for kind in self._kinds:
            for one, several in map(self._forms, self._config["objects"][kind]["usual"]):
                for template in refused["with_object"][part]:
                    yield Instruction(self._fill(template, one, several), None, template)
                if kind in self._sortable:
                    for template in refused["no_bin"][part]:
                        yield Instruction(self._fill(template, one, several), None, template)
                    continue
                for place in self._bins:
                    for template in refused["not_sortable"][part]:
                        name = self._config["bins"][place]["usual"][0]
                        yield Instruction(self._fill(template, one, several, name), None, f"{template} (no slot)")
        for text in refused["other"][part]:
            yield Instruction(text, None, text)

    def _names(self, kind: str, part: str) -> list[tuple[str, str]]:
        entry = self._config["objects"][kind]
        return [self._forms(name) for name in (*entry["usual"], *(entry[part] if part != "training" else ()))]

    def _bin_names(self, place: str, part: str) -> list[str]:
        entry = self._config["bins"][place]
        return [*entry["usual"], *(entry[part] if part != "training" else ())]

    @staticmethod
    def _forms(name: Sequence[str]) -> tuple[str, str]:
        return name[0], name[-1]

    def _fill(self, template: str, one: str, several: str, bin_name: str = "") -> str:
        pronoun = "them" if one in self._config["several"] else "it"
        if pronoun == "them":
            template = template.replace("{it} is", "they are").replace("{it} belongs", "they belong")
            if not one.startswith("pair"):  # a pair of pliers is, but pliers are
                template = template.replace(" a {o}", " some {o}").replace("{o} is", "{o} are")
                template = template.replace("its place", "their place").replace("its home", "their home")
                template = template.replace("Is the {o}", "Are the {o}").replace("is the {o}", "are the {o}")
        text = template.format(o=one, os=several, bin=bin_name, it=pronoun)
        return _with_article(text)


def _with_article(text: str) -> str:
    """`a` becomes `an` before a vowel sound, and the sentence begins with a capital."""
    text = re.sub(r"\b([Aa]) (?=[aeio]|Allen|L-|L |M12)", r"\1n ", text)
    return text[0].upper() + text[1:]
