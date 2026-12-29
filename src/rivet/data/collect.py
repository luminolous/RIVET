"""Makes the episodes of one command: record the controller, replay it, keep what the replay saw."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from rivet.data.episodes import Episode, encode_image
from rivet.data.recorder import Recorder
from rivet.envs import STATE_SIZES, BenchEnv
from rivet.sim import Robot


def split_seeds(config: Mapping[str, Any], split: str, count: int) -> range:
    """Seeds of the first commands of a split. Raises ValueError if the split has not that many."""
    entry = config["splits"][split]
    if count > entry["max_commands"]:
        raise ValueError(f"{split} has room for {entry['max_commands']} commands, not {count}")
    return range(entry["first_seed"], entry["first_seed"] + count)


def split_of(config: Mapping[str, Any], seed: int) -> str | None:
    """The split a seed belongs to, or None."""
    for split, entry in config["splits"].items():
        if entry["first_seed"] <= seed < entry["first_seed"] + entry["max_commands"]:
            return split
    return None


class Collector:
    """Turns seeds into episodes. Images and state come from the replay, not from the controller.

    The controller and the environment may hold the elbow differently. In the replay, everything the
    policy learns from was really caused by the stored actions, and each command is known to succeed.
    """

    def __init__(self, configs: Mapping[str, Mapping[str, Any]]) -> None:
        """`configs` holds the content of the files in `DATA_CONFIG_NAMES` and `dataset.yaml` by name."""
        self._config = configs["dataset"]
        self._blind = BenchEnv({**configs, "observation": {"cameras": {}}})
        self._recorder = Recorder(self._blind, configs)
        self._env = BenchEnv(configs)

    def close(self) -> None:
        self._blind.close()
        self._env.close()

    def collect(self, seed: int) -> tuple[dict[str, Any], list[Episode]]:
        """A summary of the command and its episodes. A failed command has no episodes."""
        first = self._config["splits"][split_of(self._config, seed)]["first_seed"]
        entry = self._config["cycle"][(seed - first) % len(self._config["cycle"])]
        recording = self._recorder.record(seed, entry["task"], entry["mode"])
        summary = {**entry, "moves": 0, "steps": 0, "problem": ""}
        if recording.problems:
            return {**summary, "problem": f"controller: {'; '.join(recording.problems)}"}, []
        if not all(d.placed for d in recording.demonstrations):
            # The repeat succeeded, but the policy should not learn the attempt that failed.
            return {**summary, "problem": "controller: needed a second attempt"}, []

        env, quality = self._env, self._config["jpeg_quality"]
        observation, info = env.reset(seed=seed, options=dict(entry))
        cameras = [name for name in observation if name not in STATE_SIZES]
        steps = []
        for action in recording.actions:
            images = {camera: encode_image(observation[camera], quality) for camera in cameras}
            state = {name: observation[name] for name in STATE_SIZES}
            steps.append((images, state, _object_poses(env.robot)))
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        if not info["success"]:
            reason = info["failure"] or "; ".join(info["collisions"]) or "not done"
            return {**summary, "problem": f"replay: {reason}"}, []

        episodes = []
        begin = 0
        command = recording.command
        for number, demonstration in enumerate(recording.demonstrations):
            rows = steps[begin : begin + len(demonstration.actions)]
            details = {
                "seed": seed,
                "move": number,
                "task": command.task,
                "command_kind": command.kind or "",
                "command_place": command.place or "",
                "object": demonstration.name,
                "kind": demonstration.kind,
                "place": demonstration.place,
                "mode": entry["mode"],
                "objects": list(env.robot.objects),
            }
            episodes.append(
                Episode(
                    info=details,
                    actions=demonstration.actions[: len(rows)],
                    state={name: np.stack([row[1][name] for row in rows]) for name in STATE_SIZES},
                    images={camera: [row[0][camera] for row in rows] for camera in cameras},
                    object_poses=np.stack([row[2] for row in rows]),
                )
            )
            begin += len(demonstration.actions)
        return {**summary, "moves": len(episodes), "steps": len(steps)}, episodes


def _object_poses(robot: Robot) -> np.ndarray:
    return np.stack([robot.data.joint(f"{name}_free").qpos for name in robot.objects]).astype(np.float32)
