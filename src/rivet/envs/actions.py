"""Layout of an action: where the hand should be and how far the fingers should close."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

POSITION = slice(0, 3)
"""Target position of `grasp_tcp` in the world, in metres."""
ROTATION = slice(3, 9)
"""x and y axis of the target hand frame in the world. Unlike angles, they never jump."""
HAND = slice(9, 15)
"""Finger joint targets in radians, in the order of `HAND_JOINTS`."""
ACTION_SIZE = 15


def encode_action(position_m: ArrayLike, rotation: ArrayLike, hand_rad: ArrayLike) -> np.ndarray:
    """Pack a hand pose (position and 3x3 matrix) and finger joint targets into one action."""
    axes = np.asarray(rotation, dtype=float)[:, :2]
    return np.concatenate([position_m, axes.T.ravel(), hand_rad]).astype(np.float32)


def decode_rotation(action: ArrayLike) -> np.ndarray | None:
    """Rotation matrix of an action. The two axes are made exact, because a policy only comes close.

    Returns None if they are too short or too parallel to give a direction.
    """
    first, second = np.asarray(action, dtype=float)[ROTATION].reshape(2, 3)
    length = np.linalg.norm(first)
    if length < 1e-3:
        return None
    x = first / length
    rest = second - (second @ x) * x
    length = np.linalg.norm(rest)
    if length < 1e-3:
        return None
    y = rest / length
    return np.column_stack([x, y, np.cross(x, y)])
