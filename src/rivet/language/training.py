"""Trains the network of the reader, and measures any method of reading."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from rivet.language.encoder import SentenceEncoder
from rivet.language.reader import ReaderGroup, ReaderNetwork, labels_of
from rivet.language.sentences import Instruction
from rivet.tasks import TASKS, Command, TaskLayout


def with_variants(
    instructions: Sequence[Instruction], around: Mapping[str, Sequence[str]], most_per_wording: int, seed: int
) -> list[Instruction]:
    """Some sentences of every wording, each as it is and once more with a small change.

    The change is a missing mark at the end, or small words of `around` before or after the sentence. The encoder
    ignores capitals. Short remarks that are refused get no small words: "Clear." with "please" is a command.
    """
    rng = np.random.default_rng(seed)
    wordings: dict[Any, list[Instruction]] = {}
    for i in instructions:
        wordings.setdefault((i.wording, group_of(i.command)), []).append(i)
    found = []
    for group in wordings.values():
        for k in rng.permutation(len(group))[:most_per_wording]:
            i = group[k]
            bare = i.text.rstrip(".?!")
            before, after = (str(rng.choice(around[side])) if rng.random() < 0.5 else "" for side in around)
            if (before or after) and (i.command is not None or "{" in i.wording or len(i.wording.split()) > 2):
                bare = " ".join(filter(None, (before, bare, after)))
            found += [i, Instruction(bare, i.command, i.wording)]
    return found


def group_of(command: Command | None) -> str:
    """The group in which a sentence is counted: a task, `tidy one kind`, or `refuse`."""
    if command is None:
        return "refuse"
    return "tidy one kind" if command.task == "tidy" and command.kind else command.task


def sampling_weights(instructions: Sequence[Instruction], refused_share: float) -> np.ndarray:
    """How often each sentence is drawn, so that every command and every wording gets its share.

    Without this, sort would fill most of a batch: it has far more combinations of names. Half of the share of
    tidy goes to tidying everything, the other half to single kinds.
    """
    counts: dict[Any, dict[str, int]] = {}
    for i in instructions:
        wordings = counts.setdefault(i.command, {})
        wordings[i.wording] = wordings.get(i.wording, 0) + 1
    groups = [group_of(command) for command in counts]
    weights = []
    for i in instructions:
        group = group_of(i.command)
        share = refused_share if group == "refuse" else (1 - refused_share) / len(TASKS) / groups.count(group)
        if group.startswith("tidy"):
            share /= 2
        wordings = counts[i.command]
        weights.append(share / len(wordings) / wordings[i.wording])
    return np.array(weights) / np.sum(weights)


def train_reader(
    config: Mapping[str, Any],
    instructions: Sequence[Instruction],
    around: Mapping[str, Sequence[str]],
    encoder: SentenceEncoder,
    layout: TaskLayout,
) -> tuple[ReaderGroup, list[tuple[int, int, float]]]:
    """Train on some sentences. `around` is that section of `configs/language.yaml`.

    Returns the networks, and the loss of each at every 100th step as (network, step, loss).
    """
    settings = config["training"]
    instructions = with_variants(instructions, around, settings["most_per_wording"], settings["seed"])
    vectors, real = encoder.encode([i.text for i in instructions], config["vectors"])
    labels = torch.tensor([labels_of(i.command, layout) for i in instructions])
    weights = sampling_weights(instructions, settings["refused_share"])
    networks, log = [], []
    for number in range(settings["networks"]):
        torch.manual_seed(settings["seed"] + number)
        rng = np.random.default_rng(settings["seed"] + number)
        network = ReaderNetwork(
            config["vectors"], config["width"], config["dropout"], len(layout.homes), len(layout.bins)
        )
        optimizer = torch.optim.AdamW(
            network.parameters(), settings["learning_rate"], weight_decay=settings["weight_decay"]
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["steps"])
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
                log.append((number, step, loss.item()))
        networks.append(network)
    return ReaderGroup(networks).eval(), log


def score(instructions: Sequence[Instruction], commands: Sequence[Command | None]) -> dict[str, tuple[int, int]]:
    """Right and all sentences per group of `group_of`. Only a completely right command counts."""
    result = {}
    for name in (*TASKS, "tidy one kind", "refuse"):
        rows = [k for k, i in enumerate(instructions) if group_of(i.command) == name]
        result[name] = sum(commands[k] == instructions[k].command for k in rows), len(rows)
    return result


def mean_share(scores: Mapping[str, tuple[int, int]], names: Sequence[str] = TASKS) -> float:
    """Share of right sentences, where each of the named groups counts equally."""
    return float(np.mean([right / total for right, total in (scores[name] for name in names)]))
