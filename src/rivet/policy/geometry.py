"""Hand poses and actions relative to the hand, for batches."""

from __future__ import annotations

import torch

from rivet.envs.actions import HAND, POSITION, ROTATION


def quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of unit quaternions in the order w, x, y, z."""
    w, x, y, z = torch.nn.functional.normalize(quaternion, dim=-1).unbind(-1)
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return torch.stack(rows, dim=-1).unflatten(-1, (3, 3))


def rotation_from_vector(vector: torch.Tensor) -> torch.Tensor:
    """Rotation matrices for a turn about the direction of each vector by its length."""
    angle = vector.norm(dim=-1, keepdim=True)
    axis = vector / angle.clamp_min(1e-9)
    return quaternion_to_matrix(torch.cat([torch.cos(angle / 2), axis * torch.sin(angle / 2)], dim=-1))


def axes(rotation: torch.Tensor) -> torch.Tensor:
    """The x and y axis of rotation matrices in one row, as in an action."""
    return rotation[..., :2].transpose(-1, -2).flatten(-2)


def to_hand_frame(actions: torch.Tensor, position: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Actions (batch x count x 15) as seen from the hand. Finger targets stay as they are."""
    turned = actions[..., ROTATION].unflatten(-1, (2, 3)) @ rotation[:, None]
    moved = (actions[..., POSITION] - position[:, None]) @ rotation
    return torch.cat([moved, turned.flatten(-2), actions[..., HAND]], dim=-1)


def to_world_frame(actions: torch.Tensor, position: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """The inverse of `to_hand_frame`."""
    back = rotation.transpose(-1, -2)
    turned = actions[..., ROTATION].unflatten(-1, (2, 3)) @ back[:, None]
    moved = actions[..., POSITION] @ back + position[:, None]
    return torch.cat([moved, turned.flatten(-2), actions[..., HAND]], dim=-1)
