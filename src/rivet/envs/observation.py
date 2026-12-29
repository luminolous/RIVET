"""Camera images and sensor values, as the policy receives them.

Everything here could be measured on a real robot. Object poses are left out on purpose.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np

from rivet.sim import ARM_JOINTS, HAND_JOINTS, Robot

STATE_SIZES = {
    "arm_positions_rad": len(ARM_JOINTS),
    "arm_speeds_rad_s": len(ARM_JOINTS),
    "hand_positions_rad": len(HAND_JOINTS),
    "hand_speeds_rad_s": len(HAND_JOINTS),
    "finger_touch_n": 3,
    "wrist_force_n": 3,
    "wrist_torque_nm": 3,
}
"""Parts of the robot state and the number of values in each."""


class Observer:
    """Reads the cameras and sensors of a robot. Close it after use, or use it in a `with` block."""

    def __init__(self, robot: Robot, config: Mapping[str, Any]) -> None:
        """`config` is the content of `configs/observation.yaml`."""
        self._robot = robot
        self._views: dict[str, tuple[tuple[int, int], tuple[slice, slice]]] = {}
        for name, view in config["cameras"].items():
            robot.model.camera(name)  # raises KeyError with the valid names
            (width, height), (kept_width, kept_height) = view["render_size"], view["image_size"]
            if kept_width > width or kept_height > height:
                raise ValueError(f"image_size of {name} is larger than its render_size")
            left, top = (width - kept_width) // 2, (height - kept_height) // 2
            middle = slice(top, top + kept_height), slice(left, left + kept_width)
            self._views[name] = (width, height), middle
        # A renderer has a fixed image size, so cameras of the same size share one.
        self._renderers = {
            (width, height): mujoco.Renderer(robot.model, height, width)
            for width, height in {size for size, _ in self._views.values()}
        }

    def __enter__(self) -> Observer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Free the graphics memory."""
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    def images(self) -> dict[str, np.ndarray]:
        """One RGB image per camera, by camera name, as `uint8` arrays of height x width x 3."""
        return {name: self._render(name) for name in self._views}

    def geom_ids(self) -> dict[str, np.ndarray]:
        """For checks only: which geom each pixel of the images shows, or -1."""
        for renderer in self._renderers.values():
            renderer.enable_segmentation_rendering()
        try:
            images = {name: self._render(name) for name in self._views}
        finally:
            for renderer in self._renderers.values():
                renderer.disable_segmentation_rendering()
        is_geom = {name: image[..., 1] == mujoco.mjtObj.mjOBJ_GEOM for name, image in images.items()}
        return {name: np.where(is_geom[name], image[..., 0], -1) for name, image in images.items()}

    def _render(self, name: str) -> np.ndarray:
        size, middle = self._views[name]
        renderer = self._renderers[size]
        renderer.update_scene(self._robot.data, camera=name)
        return renderer.render()[middle].copy()

    def state(self) -> dict[str, np.ndarray]:
        """Robot state by name, see `STATE_SIZES`. The wrist load includes the weight of the hand."""
        robot = self._robot
        return {
            "arm_positions_rad": robot.arm_positions_rad.copy(),
            "arm_speeds_rad_s": robot.arm_speeds_rad_s.copy(),
            "hand_positions_rad": robot.hand_positions_rad.copy(),
            "hand_speeds_rad_s": robot.hand_speeds_rad_s.copy(),
            "finger_touch_n": robot.finger_touch_n,
            "wrist_force_n": robot.data.sensor("wrist_force").data.copy(),
            "wrist_torque_nm": robot.data.sensor("wrist_torque").data.copy(),
        }
