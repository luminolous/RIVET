"""Follows the object to move, using only what the cameras, joints and fingers report."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rivet.control import HandKinematics
from rivet.data import DemonstrationDataset
from rivet.policy.images import Cameras, Findings, ObjectFinder

WRIST, OVERHEAD = "wrist_cam", "overhead_cam"


@dataclass(frozen=True)
class Estimate:
    """Where the object seems to be."""

    position_m: np.ndarray
    """In the world. On the bench, the height is zero."""
    direction: np.ndarray
    """Unit vector at `symmetry` times the angle about the vertical. Zero if no direction is known."""
    confidence: np.ndarray
    """How clearly the wrist and the overhead camera see the object now, 0 to 1."""

    def row(self) -> np.ndarray:
        """All seven numbers in one row."""
        return np.concatenate([self.position_m, self.direction, self.confidence]).astype(np.float32)


class ObjectTracker:
    """Combines both cameras over time.

    The wrist camera is far more exact, so it counts as soon as it sees the object. Until then, all
    overhead images count by their confidence, because the arm often hides the object. While the
    fingers hold the object, it moves with the hand.
    """

    def __init__(self, config: Mapping[str, Any], observation: Mapping[str, Any]) -> None:
        """`config` is the content of `configs/finder.yaml`, `observation` of `configs/observation.yaml`."""
        self._config = config["tracker"]
        self._symmetry = config["symmetry"]
        self._kinds = tuple(self._symmetry)
        self._cameras = Cameras(observation)
        self._hand = HandKinematics()
        self.start(self._kinds[0])

    def start(self, kind: str) -> None:
        """Forget everything and follow an object of this kind."""
        self._kind = self._kinds.index(kind)
        self._order = self._symmetry[kind]
        self._sums = {camera: np.zeros(5) for camera in (OVERHEAD, WRIST)}  # weight, x, y and direction
        self._held: tuple[np.ndarray, float] | None = None
        self._last = np.zeros(3), np.zeros(2)

    def update(self, observation: Mapping[str, np.ndarray], findings: Mapping[str, Findings], row: int = 0) -> Estimate:
        """`findings` holds the answers of the finders by camera; `row` is the image that belongs to now."""
        arm = observation["arm_positions_rad"]
        hand_position, hand_rotation = self._hand.pose(arm)
        hand_yaw = float(np.arctan2(hand_rotation[1, 0], hand_rotation[0, 0]))
        confidence = np.array([float(findings[camera].confidence[row, self._kind]) for camera in (WRIST, OVERHEAD)])

        pressing = (observation["finger_touch_n"] > self._config["holding_n"]).sum()
        if pressing >= self._config["holding_fingers"]:
            if self._held is None:
                position, code = self._last
                self._held = hand_rotation.T @ (position - hand_position), self._angle(code) - hand_yaw
                for sums in self._sums.values():
                    sums[:] = 0.0  # it will lie somewhere else afterwards
            offset, turn = self._held
            self._last = hand_position + hand_rotation @ offset, self._code(turn + hand_yaw)
            return Estimate(*self._last, confidence)
        if self._held is not None:
            self._held = None
            self._last = self._last[0] * [1, 1, 0], self._last[1]

        for camera, certain in zip((WRIST, OVERHEAD), confidence):
            settings = self._config[camera]
            sums = self._sums[camera]
            sums *= settings["memory"]
            if certain < settings["min_confidence"]:
                continue
            pixel = findings[camera].pixels[row, self._kind].numpy().astype(float)
            place = self._cameras.view(camera, arm).on_plane(pixel[None], 0.0)[0]
            code = findings[camera].direction[row, self._kind].numpy().astype(float)
            if camera == WRIST:
                x, y = np.cos(self._angle(code)), np.sin(self._angle(code))
                ahead = hand_rotation @ [x, y, 0.0]
                code = self._code(float(np.arctan2(ahead[1], ahead[0])))
            sums += certain**2 * np.array([1.0, *place[:2], *code])
        for camera in (WRIST, OVERHEAD):
            weight, x, y, *code = self._sums[camera]
            if weight > self._config[camera]["min_weight"]:
                length = np.hypot(*code)
                self._last = np.array([x / weight, y / weight, 0.0]), np.array(code) / max(length, 1e-9)
                break
        return Estimate(self._last[0], self._last[1] if self._order else np.zeros(2), confidence)

    def _angle(self, code: np.ndarray) -> float:
        return float(np.arctan2(code[1], code[0])) / self._order if self._order else 0.0

    def _code(self, angle: float) -> np.ndarray:
        return np.array([np.cos(self._order * angle), np.sin(self._order * angle)]) if self._order else np.zeros(2)


def look(finders: Mapping[str, ObjectFinder], images: Mapping[str, np.ndarray]) -> dict[str, Findings]:
    """Run every finder on the images of its camera (batch x height x width x 3)."""
    return {camera: finder.find(torch.as_tensor(images[camera])) for camera, finder in finders.items()}


def track_moves(
    data: DemonstrationDataset,
    finders: Mapping[str, ObjectFinder],
    config: Mapping[str, Any],
    observation: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """What the tracker says at every step of all recorded moves, by episode name, one row per step.

    It gets the recorded images and robot state, like in a live scene, and the kind of the object.
    """
    tracker = ObjectTracker(config, observation)
    estimates, begin = {}, 0
    for episode, name in enumerate(data.names):
        steps = [data[i] for i in range(begin, begin + data.length(episode))]
        begin += len(steps)
        findings = look(finders, {camera: np.stack([step[camera] for step in steps]) for camera in finders})
        tracker.start(data.infos[episode]["kind"])
        estimates[name] = np.stack([tracker.update(step, findings, row).row() for row, step in enumerate(steps)])
    return estimates
