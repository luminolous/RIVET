"""Trains the network of the reader, and measures any method of reading."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from rivet.language.encoder import SentenceEncoder
from rivet.language.reader import ReaderNetwork, labels_of
from rivet.language.sentences import Instruction
from rivet.tasks import TASKS, Command, TaskLayout


def with_variants(instructions: Sequence[Instruction]) -> list[Instruction]:
    """Every sentence as it is, and once more without the mark at its end. The encoder ignores capitals."""
    bare = [Instruction(i.text.rstrip(".?!"), i.command, i.wording) for i in instructions]
    return [*instructions, *bare]


def sampling_weights(instructions: Sequence[Instruction], refused_share: float) -> np.ndarray:
    """How often each sentence is drawn, so that every command and every wording gets its share.

    Without this, sort would fill most of a batch: it has far more combinations of names.
    """
    counts: dict[Any, dict[str, int]] = {}
    for i in instructions:
        wordings = counts.setdefault(i.command, {})
        wordings[i.wording] = wordings.get(i.wording, 0) + 1
    per_task = {task: sum(c is not None and c.task == task for c in counts) for task in TASKS}
    weights = []
    for i in instructions:
        share = refused_share if i.command is None else (1 - refused_share) / len(TASKS) / per_task[i.command.task]
        wordings = counts[i.command]
        weights.append(share / len(wordings) / wordings[i.wording])
    return np.array(weights) / np.sum(weights)


def train_reader(
    config: Mapping[str, Any], instructions: Sequence[Instruction], encoder: SentenceEncoder, layout: TaskLayout
) -> tuple[ReaderNetwork, list[tuple[int, float]]]:
    """Train on some sentences. Returns the network and the loss at every 100th step."""
    settings = config["training"]
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    instructions = with_variants(instructions)
    vectors, real = encoder.encode([i.text for i in instructions], config["vectors"])
    labels = torch.tensor([labels_of(i.command, layout) for i in instructions])
    weights = sampling_weights(instructions, settings["refused_share"])
    network = ReaderNetwork(
        config["vectors"], config["width"], config["dropout"], len(layout.homes), len(layout.bins)
    )
    optimizer = torch.optim.AdamW(
        network.parameters(), settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["steps"])
    log = []
    for step in range(1, settings["steps"] + 1):
        rows = torch.as_tensor(rng.choice(len(instructions), settings["batch_size"], p=weights))
        answers = network(vectors[rows], real[rows])
        loss = sum(
            functional.cross_entropy(scores, right, reduction="sum") / len(rows)
            for scores, right in zip(answers, labels[rows].T)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 100 == 0:
            log.append((step, loss.item()))
    return network.eval(), log


def score(instructions: Sequence[Instruction], commands: Sequence[Command | None]) -> dict[str, tuple[int, int]]:
    """Right and all sentences per task, and for those that must be refused. Only a completely right command counts."""
    result = {}
    for name in (*TASKS, "refuse"):
        rows = [k for k, i in enumerate(instructions) if (i.command.task if i.command else "refuse") == name]
        result[name] = sum(commands[k] == instructions[k].command for k in rows), len(rows)
    return result


def mean_share(scores: Mapping[str, tuple[int, int]], names: Sequence[str] = TASKS) -> float:
    """Share of right sentences, where each of the named groups counts equally."""
    return float(np.mean([right / total for right, total in (scores[name] for name in names)]))
