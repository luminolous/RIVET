"""Training samples: robot state, hand pose, command and the actions that follow."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rivet.control import HandKinematics
from rivet.data import DemonstrationDataset
from rivet.envs import STATE_SIZES
from rivet.tasks import TASKS, TaskLayout


class CommandEncoder:
    """Turns a command into numbers: one for each task, kind of object and place."""

    def __init__(self, layout: TaskLayout) -> None:
        self._entries = [
            *(f"task {name}" for name in TASKS),
            *(f"kind {name}" for name in layout.homes),
            *(f"place {name}" for name in layout.places),
        ]

    @property
    def size(self) -> int:
        return len(self._entries)

    def encode(self, task: str, kind: str | None, place: str | None) -> np.ndarray:
        """Kind and place stay empty for tidy."""
        wanted = [f"task {task}", *([f"kind {kind}"] if kind else []), *([f"place {place}"] if place else [])]
        code = np.zeros(self.size, np.float32)
        code[[self._entries.index(entry) for entry in wanted]] = 1.0
        return code


def join_state(observation: Mapping[str, np.ndarray]) -> np.ndarray:
    """All parts of the robot state in one row, in the order of `STATE_SIZES`."""
    return np.concatenate([observation[name] for name in STATE_SIZES], axis=-1).astype(np.float32)


class PolicySamples:
    """The moves of some tasks in one dataset file, ready for `torch.utils.data.DataLoader`."""

    def __init__(self, path: Path, config: Mapping[str, Any], encoder: CommandEncoder) -> None:
        """`config` is the content of a `configs/policy_*.yaml` file."""
        self._exact_poses = config["exact_poses"]
        self._cameras = tuple(config.get("cameras", ()))
        self._data = DemonstrationDataset(
            path,
            config["action_count"],
            exact_poses=self._exact_poses,
            tasks=config["tasks"],
            images=bool(self._cameras),
        )
        self.infos = self._data.infos
        kinematics = HandKinematics()
        arms = self._data.all_states("arm_positions_rad")
        poses = [kinematics.pose(arm) for arm in arms]
        self._positions = np.array([position for position, _ in poses], np.float32)
        self._rotations = np.array([rotation for _, rotation in poses], np.float32)
        self._jacobians = np.array([kinematics.jacobian(arm) for arm in arms], np.float32)
        self._commands = [
            encoder.encode(info["task"], info["command_kind"], info["command_place"]) for info in self.infos
        ]
        self._rows = [list(info["objects"]).index(info["object"]) for info in self.infos]

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return self._prepare(index, self._data[index])

    def numbers(self, index: int) -> dict[str, np.ndarray]:
        """A sample without its images. This is much faster."""
        return self._prepare(index, self._data.numbers(index))

    def _prepare(self, index: int, sample: dict[str, Any]) -> dict[str, np.ndarray]:
        episode = sample["episode"]
        result = {
            "state": join_state(sample),
            "hand_position": self._positions[index],
            "hand_rotation": self._rotations[index],
            "jacobian": self._jacobians[index],
            "command": self._commands[episode],
            "actions": sample["actions"],
            "is_real": sample["is_real"],
            # A copy, because torch wants arrays it may write to.
            **{camera: sample[camera].copy() for camera in self._cameras if camera in sample},
        }
        if self._exact_poses:
            result["object_pose"] = sample["object_poses"][self._rows[episode]]
        return result
