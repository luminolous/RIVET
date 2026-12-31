"""Reads a sentence into a structured command, or refuses it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from rivet.language.encoder import VECTOR_SIZE, SentenceEncoder
from rivet.language.spelling import Spelling, english_words
from rivet.tasks import TASKS, Command, TaskLayout
from rivet.tasks.places import HAND_OVER_ZONE

REFUSE = len(TASKS)
_IGNORE = -100  # what `cross_entropy` leaves out


@dataclass(frozen=True)
class Reading:
    """How a sentence was understood."""

    command: Command | None
    """None if the sentence is refused."""
    confidence: float
    """How sure the reader is of `best`, from 0 to 1."""
    best: Command | None
    """The most likely meaning, also if it was too unsure to be carried out."""


class ReaderNetwork(nn.Module):
    """Answers three questions about the vectors of a sentence: which task, which kind of object, which bin.

    To the second question, there is one more answer than there are kinds: everything. It only counts for tidy.

    The questions are answered apart, so kinds and bins can be combined in ways that training did not show.
    """

    def __init__(self, vectors: str, width: int, dropout: float, kinds: int, bins: int) -> None:
        """`vectors` is what `SentenceEncoder.encode` was asked for."""
        super().__init__()
        self._split = vectors == "both"
        self.enter = nn.Sequential(
            nn.LayerNorm(VECTOR_SIZE), nn.Linear(VECTOR_SIZE, width), nn.GELU(), nn.Dropout(dropout)
        )
        self.look = nn.Linear(width, 3)  # how much each question looks at each word
        self.answers = nn.ModuleList(nn.Linear(width, size) for size in (len(TASKS) + 1, kinds + 1, bins))

    def forward(self, vectors: torch.Tensor, real: torch.Tensor) -> list[torch.Tensor]:
        """Scores for tasks and refusal, kinds and everything, and bins; each is sentences x choices."""
        words = self.enter(vectors)
        visible = real[..., None].repeat(1, 1, 3)
        if self._split:  # the first vector stands for the whole sentence
            visible[:, 1:, 0] = False
            visible[:, 0, 1:] = False
        share = self.look(words).masked_fill(~visible, -torch.inf).softmax(1)
        seen = (share[..., None] * words[:, :, None]).sum(1)
        return [answer(seen[:, i]) for i, answer in enumerate(self.answers)]


class ReaderGroup(nn.Module):
    """Several networks that were trained from different random starts. Their mean answer is steadier than any one."""

    def __init__(self, networks: Sequence[ReaderNetwork]) -> None:
        super().__init__()
        self.networks = nn.ModuleList(networks)

    def forward(self, vectors: torch.Tensor, real: torch.Tensor) -> list[torch.Tensor]:
        """Like `ReaderNetwork`; the softmax of these scores is the mean of the shares of all networks."""
        answers = zip(*(network(vectors, real) for network in self.networks))
        return [torch.stack([scores.softmax(-1) for scores in group]).mean(0).log() for group in answers]


class CommandReader:
    """The encoder and a trained network. It never sees images or poses, only the sentence."""

    def __init__(
        self,
        network: nn.Module,
        encoder: SentenceEncoder,
        vectors: str,
        layout: TaskLayout,
        min_confidence: float,
        spelling: Spelling | None = None,
    ) -> None:
        """Without `spelling`, sentences are read as they were typed."""
        self._network, self._encoder, self._vectors = network.eval(), encoder, vectors
        self._kinds, self._bins, self._sortable = list(layout.homes), list(layout.bins), set(layout.sortable)
        self.min_confidence = min_confidence
        self._spelling = spelling

    def corrected(self, text: str) -> str:
        """The sentence as it is read, with typing mistakes corrected."""
        return self._spelling.corrected(text) if self._spelling else text

    def read(self, texts: Sequence[str]) -> list[Reading]:
        """Read sentences. One that is unclear, or asks for something impossible, has no command."""
        return self.decide(*self._encoder.encode([self.corrected(text) for text in texts], self._vectors))

    @torch.no_grad()
    def decide(self, vectors: torch.Tensor, real: torch.Tensor) -> list[Reading]:
        """Like `read`, for sentences that are encoded already."""
        tasks, kinds, bins = (scores.softmax(-1) for scores in self._network(vectors, real))
        readings = []
        for task_share, kind_share, bin_share in zip(tasks, kinds, bins):
            number = int(task_share.argmax())
            confidence, command = float(task_share[number]), None
            if number != REFUSE:
                choices = kind_share if TASKS[number] == "tidy" else kind_share[: len(self._kinds)]
                kind = [*self._kinds, None][int(choices.argmax())]
                confidence *= float(choices.max())
                place = HAND_OVER_ZONE if TASKS[number] == "fetch" else None
                if TASKS[number] == "sort":
                    place = self._bins[int(bin_share.argmax())]
                    confidence *= float(bin_share.max())
                if TASKS[number] != "sort" or kind in self._sortable:
                    command = Command(TASKS[number], kind, place)
            readings.append(Reading(command if confidence >= self.min_confidence else None, confidence, command))
        return readings


def labels_of(command: Command | None, layout: TaskLayout) -> tuple[int, int, int]:
    """The right answers to the three questions. Questions that a sentence does not raise are left out."""
    if command is None:
        return REFUSE, _IGNORE, _IGNORE
    kind = list(layout.homes).index(command.kind) if command.kind else len(layout.homes)
    place = list(layout.bins).index(command.place) if command.task == "sort" else _IGNORE
    return TASKS.index(command.task), kind, place


def load_reader(path: Path, config: Mapping[str, Any], repository: Path, layout: TaskLayout) -> CommandReader:
    """A reader that `scripts/train_reader.py` saved. `config` is the content of `configs/reader.yaml`."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["revision"] != config["encoder"]["revision"]:
        raise ValueError(f"{path} was trained with another version of the encoder")
    sizes = state["vectors"], state["width"], 0.0, len(layout.homes), len(layout.bins)
    network = ReaderGroup([ReaderNetwork(*sizes) for _ in range(state["networks"])])
    network.load_state_dict(state["network"])
    folder = repository / config["encoder"]["folder"]
    spelling = Spelling(state["words"], state["name_words"], english_words(folder), config["short_forms"])
    encoder = SentenceEncoder(folder)
    return CommandReader(network, encoder, state["vectors"], layout, config["min_confidence"], spelling)
