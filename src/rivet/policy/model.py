"""A transformer that predicts the next actions from what the robot knows at one moment."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from rivet.envs import ACTION_SIZE, STATE_SIZES
from rivet.policy.geometry import axes, quaternion_to_matrix, rotation_from_vector, to_hand_frame, to_world_frame

STATE_SIZE = sum(STATE_SIZES.values())
_HAND_POSE_SIZE = 9
_OBJECT_SIZE = 12
_ESTIMATE_SIZE = 8
_CONFIDENCE_SIZE = 2
_SLOT_SIZE = 8
_ARM = slice(0, STATE_SIZES["arm_positions_rad"])
_TOUCH_BEGIN = sum(list(STATE_SIZES.values())[: list(STATE_SIZES).index("finger_touch_n")])
_TOUCH = slice(_TOUCH_BEGIN, _TOUCH_BEGIN + STATE_SIZES["finger_touch_n"])
_SPEEDS = ("arm_speeds_rad_s", "hand_speeds_rad_s")
_HOLDING_N = 0.2  # as in configs/grasping.yaml
_MIN_SPREAD = 1e-2  # values that hardly change are not blown up


class ActionTransformer(nn.Module):
    """Reads tokens for robot state, command, object and slot, and answers with one token per future action.

    What it knows of the object comes from the images, through `ObjectTracker`. Only the model that
    tests the pipeline gets the exact pose instead.

    Actions are predicted relative to the present hand pose, so the same motion looks the same
    everywhere on the bench. Mean and spread of all values are part of the model.
    """

    def __init__(self, config: Mapping[str, Any], command_size: int) -> None:
        """`config` is the content of a `configs/policy_*.yaml` file."""
        super().__init__()
        settings = config["model"]
        width, count = settings["width"], config["action_count"]
        self.action_count = count
        self.uses_exact_poses = config["exact_poses"]
        # With joint speeds, a policy can learn to carry on with its motion instead of looking.
        parts = [name for name in STATE_SIZES if config.get("use_speeds", True) or name not in _SPEEDS]
        begins = dict(zip(STATE_SIZES, np.cumsum([0, *STATE_SIZES.values()])))
        self._columns = [int(begins[name]) + i for name in parts for i in range(STATE_SIZES[name])]
        sizes = {"state": len(self._columns) + _HAND_POSE_SIZE}
        # How clearly the cameras see is a pattern of the scene that a model can learn by heart.
        self._use_confidence = not self.uses_exact_poses and config.get("use_confidence", True)
        estimate_size = _ESTIMATE_SIZE + _CONFIDENCE_SIZE * self._use_confidence
        sizes["object"] = _OBJECT_SIZE if self.uses_exact_poses else estimate_size
        if config.get("use_slot", False):
            sizes["slot"] = _SLOT_SIZE
        self._use_slot = "slot" in sizes
        for name, size in sizes.items():
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_spread", torch.ones(size))
        self.register_buffer("action_mean", torch.zeros(count, ACTION_SIZE))
        self.register_buffer("action_spread", torch.ones(count, ACTION_SIZE))

        self.readers = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(size, width), nn.GELU(), nn.Linear(width, width))
                for name, size in {**sizes, "command": command_size}.items()
            }
        )
        self.source = nn.Parameter(0.02 * torch.randn(len(self.readers), width))
        self.queries = nn.Parameter(0.02 * torch.randn(count, width))
        layer = dict(
            d_model=width,
            nhead=settings["heads"],
            dim_feedforward=4 * width,
            dropout=settings["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer), settings["encoder_layers"], enable_nested_tensor=False
        )
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), settings["decoder_layers"])
        self.answer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ACTION_SIZE))

    def values(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The numbers the model reads, before they are scaled."""
        position, rotation = batch["hand_position"], batch["hand_rotation"]
        values = {"state": torch.cat([batch["state"][:, self._columns], position, axes(rotation)], dim=-1)}
        back = rotation.transpose(-1, -2)
        place = batch["object_pose"][:, :3] if self.uses_exact_poses else batch["estimate"][:, :3]
        seen = (back @ (place - position)[..., None]).squeeze(-1)
        if self.uses_exact_poses:
            direction = axes(back @ quaternion_to_matrix(batch["object_pose"][:, 3:]))
        else:
            yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
            direction = _turn_code(batch["estimate"][:, 3:5], -yaw * batch["symmetry"])
            if self._use_confidence:
                direction = torch.cat([direction, batch["estimate"][:, 5:]], dim=-1)
        values["object"] = torch.cat([place, seen, direction], dim=-1)
        if self._use_slot:
            slot, yaw = batch["slot"], torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
            place = torch.cat([slot[:, :2], torch.zeros_like(slot[:, :1])], dim=-1)
            ahead = (back @ (place - position)[..., None]).squeeze(-1)
            turn = slot[:, 2] - yaw
            values["slot"] = torch.cat([place[:, :2], ahead, turn.cos()[:, None], turn.sin()[:, None], slot[:, 2:]], -1)
        return values

    def set_scale(self, batch: Mapping[str, torch.Tensor]) -> None:
        """Take mean and spread of all values from a large batch of training samples."""
        for name, values in self.values(batch).items():
            getattr(self, f"{name}_mean").copy_(values.mean(0))
            getattr(self, f"{name}_spread").copy_(values.std(0).clamp_min(_MIN_SPREAD))
        relative = to_hand_frame(batch["actions"], batch["hand_position"], batch["hand_rotation"])
        self.action_mean.copy_(relative.mean(0))
        self.action_spread.copy_(relative.std(0).clamp_min(_MIN_SPREAD))

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Scaled actions relative to the hand, as batch x count x 15."""
        inputs = {
            name: (values - getattr(self, f"{name}_mean")) / getattr(self, f"{name}_spread")
            for name, values in self.values(batch).items()
        }
        inputs["command"] = batch["command"]
        tokens = torch.stack([self.readers[name](inputs[name]) for name in self.readers], dim=1)
        memory = self.encoder(tokens + self.source)
        queries = self.queries.expand(len(tokens), -1, -1)
        return self.answer(self.decoder(queries, memory))

    def loss(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Mean absolute error of the scaled actions. Copies after the end of a move do not count."""
        relative = to_hand_frame(batch["actions"], batch["hand_position"], batch["hand_rotation"])
        error = (self(batch) - (relative - self.action_mean) / self.action_spread).abs().mean(-1)
        real = batch["is_real"] * batch["weight"][:, None]
        return (error * real).sum() / real.sum()

    @torch.no_grad()
    def predict(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Actions in the form `BenchEnv.step` takes, as batch x count x 15."""
        relative = self(batch) * self.action_spread + self.action_mean
        return to_world_frame(relative, batch["hand_position"], batch["hand_rotation"])


def disturb(batch: dict[str, torch.Tensor], joint_noise_rad: float) -> dict[str, torch.Tensor]:
    """Move the arm a little without changing the target actions, so they lead back to the path.

    A held object moves with the hand. Any other object, or its estimate, stays where it is.
    """
    share = torch.rand(len(batch["state"]), 1, device=batch["state"].device)
    change = share * joint_noise_rad * torch.randn_like(batch["state"][:, _ARM])
    motion = (batch["jacobian"] @ change[..., None]).squeeze(-1)
    turn = rotation_from_vector(motion[:, 3:])
    state = batch["state"].clone()
    state[:, _ARM] += change
    position = batch["hand_position"] + motion[:, :3]
    result = {**batch, "state": state, "hand_position": position, "hand_rotation": turn @ batch["hand_rotation"]}
    held = batch["state"][:, _TOUCH].min(-1).values > _HOLDING_N
    if "estimate" in batch:
        old = batch["estimate"]
        offset = (turn @ (old[:, :3] - batch["hand_position"])[..., None]).squeeze(-1)
        code = _turn_code(old[:, 3:5], motion[:, 5] * batch["symmetry"])
        moved = torch.cat([position + offset, code, old[:, 5:]], dim=-1)
        result["estimate"] = torch.where(held[:, None], moved, old)
    if "object_pose" in batch:
        pose = batch["object_pose"]
        offset = (turn @ (pose[:, :3] - batch["hand_position"])[..., None]).squeeze(-1)
        half = motion[:, 3:] / 2
        quaternion = _multiply(torch.cat([torch.ones_like(half[:, :1]), half], dim=-1), pose[:, 3:])
        moved = torch.cat([position + offset, torch.nn.functional.normalize(quaternion, dim=-1)], dim=-1)
        result["object_pose"] = torch.where(held[:, None], moved, pose)
    return result


def blur(batch: dict[str, torch.Tensor], position_m: float, direction_rad: float) -> dict[str, torch.Tensor]:
    """Make the estimates as inexact as on new images. On the training images, they are too good."""
    old = batch["estimate"]
    place = old[:, :3] + position_m * torch.randn_like(old[:, :3]) * old.new_tensor([1.0, 1.0, 0.0])
    code = _turn_code(old[:, 3:5], direction_rad * torch.randn_like(old[:, 0]) * batch["symmetry"])
    return {**batch, "estimate": torch.cat([place, code, old[:, 5:]], dim=-1)}


def _turn_code(code: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Turn vectors in the plane by an angle each."""
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([c * code[:, 0] - s * code[:, 1], s * code[:, 0] + c * code[:, 1]], dim=-1)


def _multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Product of quaternions in the order w, x, y, z."""
    w, v = first[:, :1], first[:, 1:]
    a, b = second[:, :1], second[:, 1:]
    return torch.cat([w * a - (v * b).sum(-1, keepdim=True), w * b + a * v + torch.cross(v, b, dim=-1)], dim=-1)
