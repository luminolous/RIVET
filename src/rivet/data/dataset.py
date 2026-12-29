"""Reads training samples: what the policy sees at one moment, and the actions that follow."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from rivet.data.episodes import decode_image


class DemonstrationDataset:
    """All moments of all episodes in one file. Works with `torch.utils.data.DataLoader`.

    The file is opened on first use in every process, so loader processes can share the object.
    """

    def __init__(
        self,
        path: Path,
        action_count: int,
        exact_poses: bool = False,
        tasks: Collection[str] | None = None,
        cameras: Collection[str] | None = None,
    ) -> None:
        """Every sample holds `action_count` actions. `tasks` keeps only the moves of these tasks, and
        `cameras` only the images of these cameras; without them, everything is kept.

        `exact_poses` adds the exact object poses, for checks, as answers to learn from, and for
        policies without images. An image policy must never get them as input.
        """
        if action_count < 1:
            raise ValueError("action_count must be at least 1")
        self._path = path
        self._action_count = action_count
        self._exact_poses = exact_poses
        self._file: h5py.File | None = None
        with h5py.File(path, "r") as file:
            self.names = [n for n, g in sorted(file["episodes"].items()) if not tasks or g.attrs["task"] in tasks]
            """Names of the episodes, in the order of the samples."""
            groups = [file["episodes"][name] for name in self.names]
            self.infos: list[dict[str, Any]] = [
                {key: value.item() if isinstance(value, np.generic) else value for key, value in g.attrs.items()}
                for g in groups
            ]
            # These parts are small, so they stay in memory. Only the images are read from the disk.
            self._actions = [g["actions"][()] for g in groups]
            self._states = [{key: values[()] for key, values in g["state"].items()} for g in groups]
            if cameras is None:
                cameras = list(groups[0]["images"]) if groups else []
            self._starts = [{c: g[f"images/{c}/starts"][()] for c in cameras} for g in groups]
            self._poses = [g["exact/objects"][()] for g in groups] if exact_poses else None
        self._ends = np.cumsum([len(actions) for actions in self._actions])

    def __len__(self) -> int:
        return int(self._ends[-1]) if len(self._ends) else 0

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_file": None}  # an open file cannot move to another process

    def all_states(self, name: str) -> np.ndarray:
        """One part of the robot state for all samples, in their order."""
        return np.concatenate([states[name] for states in self._states])

    def length(self, episode: int) -> int:
        """Number of steps in an episode."""
        return len(self._actions[episode])

    def locate(self, index: int) -> tuple[int, int]:
        """Number of the episode and the step in it that belong to a sample."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self._ends, index, side="right"))
        return episode, index - (int(self._ends[episode - 1]) if episode else 0)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Images and state by name, `actions`, `is_real` and `episode`.

        Near the end of an episode the last action is repeated; `is_real` is False for the copies.
        """
        sample = self.numbers(index)
        episode, step = self.locate(index)
        if self._file is None:
            self._file = h5py.File(self._path, "r")
        for camera, starts in self._starts[episode].items():
            data = self._file[f"episodes/{self.names[episode]}/images/{camera}/data"]
            sample[camera] = decode_image(data[starts[step] : starts[step + 1]])
        return sample

    def numbers(self, index: int) -> dict[str, Any]:
        """A sample without its images. This is much faster."""
        episode, step = self.locate(index)
        actions = self._actions[episode]
        rows = step + np.arange(self._action_count)
        sample: dict[str, Any] = {name: values[step] for name, values in self._states[episode].items()}
        sample["actions"] = actions[np.minimum(rows, len(actions) - 1)]
        sample["is_real"] = rows < len(actions)
        sample["episode"] = episode
        if self._poses is not None:
            sample["object_poses"] = self._poses[episode][step]
        return sample
