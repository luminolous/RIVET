"""Follows the object to move, using only what the cameras, joints and fingers report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rivet.control import HandKinematics
from rivet.policy.images import Cameras, CameraView, Findings, ObjectFinder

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
        self._copies = set(self._config["copies"])
        self._cameras = Cameras(observation)
        self._hand = HandKinematics()
        self.start(self._kinds[0])

    def start(self, kind: str, spot: np.ndarray | None = None) -> None:
        """Forget everything and follow an object of this kind.

        `spot` is its x and y. It tells copies apart; without it, the clearest one is followed.
        """
        self._name = kind
        self._kind = self._kinds.index(kind)
        self._order = self._symmetry[kind]
        self._sums = {camera: np.zeros(5) for camera in (OVERHEAD, WRIST)}  # weight, x, y and direction
        self._held: tuple[np.ndarray, float] | None = None
        self._near = spot is not None and kind in self._copies
        self.unseen_steps = 0
        """Steps in a row in which no camera saw the object and no finger held it."""
        self._last = np.array([*spot, 0.0]) if self._near else np.zeros(3), np.zeros(2)

    @property
    def is_holding(self) -> bool:
        """Whether the fingers held an object at the last update."""
        return self._held is not None

    @property
    def position_m(self) -> np.ndarray:
        """Where the object seems to be."""
        return self._last[0]

    def hand_position_m(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        return self._hand.pose(observation["arm_positions_rad"])[0]

    def candidates(
        self,
        observation: Mapping[str, np.ndarray],
        findings: Mapping[str, Findings],
        kinds: Sequence[str],
        row: int = 0,
    ) -> list[tuple[str, np.ndarray, float]]:
        """Kind, x and y, and confidence of the objects that the images show now.

        An object that both cameras see is listed once, where the wrist camera sees it. What only the overhead
        camera reports, although the wrist camera looks at the same spot, is not there.
        """
        near_view = self._cameras.view(WRIST, observation["arm_positions_rad"])
        border = self._config["border_px"]
        found: list[tuple[str, np.ndarray, float]] = []
        for camera in (WRIST, OVERHEAD):
            view = self._cameras.view(camera, observation["arm_positions_rad"])
            for kind in kinds:
                spots, confidence = self._spots(findings[camera], view, kind, row)
                sure = confidence >= self._config[camera]["min_confidence"]
                earlier = [spot for name, spot, _ in found if name == kind]
                for spot, certain in zip(spots[sure], confidence[sure]):
                    single = kind not in self._copies
                    if earlier and (single or min(np.linalg.norm(spot - e) for e in earlier) < self._config["same_m"]):
                        continue
                    if camera == OVERHEAD:
                        pixel = near_view.project(np.array([[*spot, 0.0]]))[0][0]
                        if (pixel >= border).all() and (pixel <= np.array(near_view.size) - border).all():
                            continue
                    found.append((kind, spot, float(certain)))
        return found

    def _spots(self, findings: Findings, view: CameraView, kind: str, row: int) -> tuple[np.ndarray, np.ndarray]:
        """x and y of the spots of a kind, and how sure each of them is."""
        number = self._kinds.index(kind)
        count = findings.confidence.shape[-1] if kind in self._copies else 1
        share = findings.confidence[row, number, :count].numpy().astype(float)
        spots = view.on_plane(findings.pixels[row, number, :count].numpy().astype(float), 0.0)[:, :2]
        if count == 1:
            return spots, share
        # Weaker answers right next to a stronger one are the same object.
        for i in range(count):
            for j in range(i + 1, count):
                if share[i] and np.linalg.norm(spots[i] - spots[j]) < self._config["same_m"]:
                    share[i], share[j] = share[i] + share[j], 0.0
        share[share < self._config["min_share"]] = 0.0
        # Copies share the belief. This is how sure one is if the others are taken for granted.
        return spots, np.clip(share / np.clip(1.0 - share.sum() + share, 1e-9, None), 0.0, 1.0)

    def update(self, observation: Mapping[str, np.ndarray], findings: Mapping[str, Findings], row: int = 0) -> Estimate:
        """`findings` holds the answers of the finders by camera; `row` is the image that belongs to now."""
        arm = observation["arm_positions_rad"]
        hand_position, hand_rotation = self._hand.pose(arm)
        hand_yaw = float(np.arctan2(hand_rotation[1, 0], hand_rotation[0, 0]))
        confidence = np.array([float(findings[camera].confidence[row, self._kind, 0]) for camera in (WRIST, OVERHEAD)])

        self.unseen_steps += 1
        pressing = (observation["finger_touch_n"] > self._config["holding_n"]).sum()
        # Fingers that touch something far from the object do not hold it.
        reach = np.linalg.norm(self._last[0][:2] - hand_position[:2])
        if pressing >= self._config["holding_fingers"] and (self._held or reach <= self._config["max_reach_m"]):
            if self._held is None:
                position, code = self._last
                self._held = hand_rotation.T @ (position - hand_position), self._angle(code) - hand_yaw
                for sums in self._sums.values():
                    sums[:] = 0.0  # it will lie somewhere else afterwards
            self.unseen_steps = 0
            offset, turn = self._held
            self._last = hand_position + hand_rotation @ offset, self._code(turn + hand_yaw)
            return Estimate(*self._last, confidence)
        if self._held is not None:
            self._held = None
            self._last = self._last[0] * [1, 1, 0], self._last[1]

        for camera in (WRIST, OVERHEAD):
            settings = self._config[camera]
            sums = self._sums[camera]
            sums *= settings["memory"]
            spots, sure = self._spots(findings[camera], self._cameras.view(camera, arm), self._name, row)
            spot = 0
            if self._near:
                away = np.linalg.norm(spots - self._last[0][:2], axis=1)
                away[sure < settings["min_confidence"]] = np.inf
                spot = int(away.argmin())
                if away[spot] > self._config["follow_m"]:
                    continue
            certain, place = sure[spot], spots[spot]
            if certain < settings["min_confidence"]:
                continue
            code = findings[camera].direction[row, self._kind, spot].numpy().astype(float)
            if camera == WRIST:
                x, y = np.cos(self._angle(code)), np.sin(self._angle(code))
                ahead = hand_rotation @ [x, y, 0.0]
                code = self._code(float(np.arctan2(ahead[1], ahead[0])))
            self.unseen_steps = 0
            sums += certain**2 * np.array([1.0, *place, *code])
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
