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
        """Kind and place are those of the present move; tidy itself names neither."""
        wanted = [f"task {task}", *([f"kind {kind}"] if kind else []), *([f"place {place}"] if place else [])]
        code = np.zeros(self.size, np.float32)
        code[[self._entries.index(entry) for entry in wanted]] = 1.0
        return code


def join_state(observation: Mapping[str, np.ndarray]) -> np.ndarray:
    """All parts of the robot state in one row, in the order of `STATE_SIZES`."""
    return np.concatenate([observation[name] for name in STATE_SIZES], axis=-1).astype(np.float32)


class PolicySamples:
    """The moves of some tasks in one dataset file, ready for `torch.utils.data.DataLoader`."""

    def __init__(
        self,
        path: Path,
        config: Mapping[str, Any],
        encoder: CommandEncoder,
        moves: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        symmetry: Mapping[str, int] | None = None,
    ) -> None:
        """`config` is the content of a `configs/policy_*.yaml` file.

        An image policy needs `moves`: what `track_moves` found in the images, by episode name, with the
        entries `estimates`, `slot` and `follows_recording`. Moves in which the images led to another object
        than the recorded one are left out. `symmetry` is that part of `configs/finder.yaml`.
        """
        self._exact_poses = config["exact_poses"]
        if self._exact_poses == (moves is not None):
            raise ValueError("a policy learns either from exact poses or from estimates out of images")
        self._data = DemonstrationDataset(
            path,
            config["action_count"],
            exact_poses=self._exact_poses,
            tasks=config["tasks"],
            cameras=(),
        )
        self.infos = self._data.infos
        kinematics = HandKinematics()
        arms = self._data.all_states("arm_positions_rad")
        poses = [kinematics.pose(arm) for arm in arms]
        self._positions = np.array([position for position, _ in poses], np.float32)
        self._rotations = np.array([rotation for _, rotation in poses], np.float32)
        self._jacobians = np.array([kinematics.jacobian(arm) for arm in arms], np.float32)
        self._commands = [
            encoder.encode(info["task"], info["kind"], info["place"]) for info in self.infos
        ]
        weighting = config["training"].get("first_steps", {"count": 0, "weight": 1.0})
        self._first_steps, self._first_weight = weighting["count"], weighting["weight"]
        lengths = [self._data.length(episode) for episode in range(len(self.infos))]
        used = [True] * len(lengths)
        if moves is not None:
            found = [moves.get(name) for name in self._data.names]
            if any(m is None or len(m["estimates"]) != length for m, length in zip(found, lengths)):
                raise ValueError(f"the estimates do not fit {path}; run scripts/find_objects.py again")
            self._estimates = np.concatenate([m["estimates"] for m in found])
            self._slots = [m["slot"].astype(np.float32) for m in found]
            self._symmetry = [symmetry[info["kind"]] for info in self.infos]
            used = [bool(m["follows_recording"]) for m in found]
        self._indices = np.flatnonzero(np.repeat(used, lengths))
        self.left_out = used.count(False)
        """Number of moves that are not used."""
        self._rows = [list(info["objects"]).index(info["object"]) for info in self.infos]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        index = int(self._indices[index])
        sample = self._data[index]
        episode, step = self._data.locate(index)
        result = {
            "state": join_state(sample),
            "hand_position": self._positions[index],
            "hand_rotation": self._rotations[index],
            "jacobian": self._jacobians[index],
            "command": self._commands[episode],
            "actions": sample["actions"],
            "is_real": sample["is_real"],
            "weight": np.float32(self._first_weight if step < self._first_steps else 1.0),
        }
        if self._exact_poses:
            result["object_pose"] = sample["object_poses"][self._rows[episode]]
        else:
            result["estimate"] = self._estimates[index]
            result["slot"] = self._slots[episode]
            result["symmetry"] = np.float32(self._symmetry[episode])
        return result
