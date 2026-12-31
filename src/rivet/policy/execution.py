"""Runs a trained model step by step in the environment."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rivet.control import HandKinematics
from rivet.policy.finder_training import build_finder
from rivet.policy.images import ObjectFinder
from rivet.policy.model import ActionTransformer
from rivet.policy.moves import Goal, MovePlanner
from rivet.policy.samples import CommandEncoder, join_state
from rivet.policy.tracker import ObjectTracker, look


def load_model(path: Path, device: str = "cpu") -> tuple[ActionTransformer, dict[str, Any], int]:
    """The averaged model of a checkpoint, its config and its training step."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = ActionTransformer(state["config"], state["command_size"]).to(device).eval()
    model.load_state_dict(state["average"])
    return model, state["config"], state["step"]


def load_eyes(
    path: Path, config: Mapping[str, Any], observation: Mapping[str, Any], tasks: Mapping[str, Any]
) -> Eyes | None:
    """The object finders that belong to a checkpoint, or None if it uses exact poses.

    `config` is the content of `configs/finder.yaml`, `observation` of `configs/observation.yaml`,
    `tasks` of `configs/tasks.yaml`.
    """
    states = torch.load(path, map_location="cpu", weights_only=True).get("finders")
    if states is None:
        return None
    return Eyes({camera: build_finder(state) for camera, state in states.items()}, config, observation, tasks)


class Eyes:
    """Chooses one object after the other from the camera images, and follows it."""

    def __init__(
        self,
        finders: Mapping[str, ObjectFinder],
        config: Mapping[str, Any],
        observation: Mapping[str, Any],
        tasks: Mapping[str, Any],
    ) -> None:
        self._finders = finders
        self._symmetry = config["symmetry"]
        self._tracker = ObjectTracker(config, observation)
        self._planner = MovePlanner(config, tasks)
        self.goal: Goal | None = None
        """The object to move now, and where it goes. None until the images show one."""
        self.is_new_move = False
        """Whether the last look began a new move."""
        self.is_done = False
        """Whether the last move is over and the images show nothing else to do."""

    def start(self, task: str, kind: str | None, place: str | None, resume: bool = False) -> None:
        """Begin with a new command. With `resume`, remember which slots are filled, else forget everything."""
        self._planner.start(task, kind, place, resume)
        self.goal = None
        self._must_choose = True

    def finish(self) -> None:
        """Remember the last slot of a command that is done."""
        self._planner.finish(self.goal)

    def look(self, observation: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """What the model reads about the object and its slot. It depends on images, joints and touch only."""
        findings = look(self._finders, {camera: observation[camera][None] for camera in self._finders})
        self.is_new_move = False
        if self._must_choose:
            chosen = self._planner.choose(self._tracker, observation, findings)
            if chosen is None and self.goal is None:
                chosen = self._planner.guess(self._tracker)
            if chosen is not None:
                self.goal, self.is_new_move, self._must_choose = chosen, True, False
        self.is_done = self._must_choose
        estimate = self._tracker.update(observation, findings)
        if not self._must_choose and self._planner.is_over(self._tracker, observation):
            self._planner.close(self.goal)
            self._must_choose = True
        return {
            "estimate": estimate.row(),
            "symmetry": np.float32(self._symmetry[self.goal.kind]),
            "slot": self.goal.slot.astype(np.float32),
        }


class Policy:
    """Chooses one action per step. Call `start` with every new command."""

    def __init__(
        self,
        model: ActionTransformer,
        config: Mapping[str, Any],
        encoder: CommandEncoder,
        device: str = "cpu",
        eyes: Eyes | None = None,
    ) -> None:
        """An image policy needs `eyes`, from `load_eyes`."""
        if model.uses_exact_poses == (eyes is not None):
            raise ValueError("a policy works either with exact poses or with eyes")
        self._eyes = eyes
        self._model = model
        self._encoder = encoder
        self._device = device
        self._older_weight = config["execution"]["older_weight"]
        self._predict_every = config["execution"].get("predict_every", 1)
        self._min_height_m = config["execution"].get("min_hand_height_m", 0.0)
        if not 1 <= self._predict_every <= model.action_count:
            raise ValueError(f"predict_every must be 1 to {model.action_count}")
        self._kinematics = HandKinematics()
        self._command: np.ndarray | None = None
        self._steps = 0
        self._chunks: list[tuple[int, np.ndarray]] = []
        """Predictions that still speak about the present step, and the steps they began at."""

    @property
    def uses_exact_poses(self) -> bool:
        return self._model.uses_exact_poses

    def start(self, task: str, kind: str | None, place: str | None, resume: bool = False) -> None:
        """Set the command and forget all earlier predictions. `resume` tells that the scene goes on.

        A policy with eyes goes on to the next object by itself. Otherwise, call this for every move.
        """
        self._task = task
        self._command = self._encoder.encode(task, kind, place)
        if self._eyes is not None:
            self._eyes.start(task, kind, place, resume)
        self._steps = 0
        self._chunks = []

    def finish(self) -> None:
        """Call after a command that succeeded, if the scene goes on afterwards."""
        if self._eyes is not None:
            self._eyes.finish()

    def act(self, observation: Mapping[str, np.ndarray], object_pose: np.ndarray | None = None) -> np.ndarray:
        """The next action for `BenchEnv.step`.

        `object_pose` is position and quaternion of the object to move. It must be given to models
        that were trained with exact poses, and to no others.
        """
        if self._command is None:
            raise RuntimeError("call start before act")
        if (object_pose is not None) != self.uses_exact_poses:
            raise ValueError("this model " + ("needs" if self.uses_exact_poses else "must not get") + " object poses")
        known = self._eyes.look(observation) if self._eyes is not None else {"object_pose": object_pose}
        if self._eyes is not None and self._eyes.is_done:
            return self._last_action  # stay where it is, but keep looking
        if self._eyes is not None and self._eyes.is_new_move:
            self._command = self._encoder.encode(self._task, self._eyes.goal.kind, self._eyes.goal.place)
            self._steps, self._chunks = 0, []
        if self._steps % self._predict_every == 0:
            self._chunks.append((self._steps, self._predict(observation, known)))
        self._chunks = [entry for entry in self._chunks if self._steps - entry[0] < len(entry[1])]
        newest_first = self._chunks[::-1]
        present = np.stack([chunk[self._steps - begin] for begin, chunk in newest_first])
        weights = self._older_weight ** np.arange(len(present))
        self._steps += 1
        action = (weights[:, None] * present).sum(0) / weights.sum()
        action[2] = max(action[2], self._min_height_m)
        self._last_action = action
        return action

    def _predict(self, observation: Mapping[str, np.ndarray], known: Mapping[str, np.ndarray]) -> np.ndarray:
        position, rotation = self._kinematics.pose(observation["arm_positions_rad"])
        values = {
            "state": join_state(observation),
            "hand_position": position,
            "hand_rotation": rotation,
            "command": self._command,
            **known,
        }
        batch = {
            name: torch.as_tensor(np.asarray(value, np.float32), device=self._device)[None]
            for name, value in values.items()
        }
        return self._model.predict(batch)[0].cpu().numpy()
