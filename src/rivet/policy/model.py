"""A transformer that predicts the next actions from what the robot knows at one moment."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from rivet.envs import ACTION_SIZE, STATE_SIZES
from rivet.policy.geometry import axes, quaternion_to_matrix, rotation_from_vector, to_hand_frame, to_world_frame
from rivet.policy.images import ImageEncoder

STATE_SIZE = sum(STATE_SIZES.values())
_HAND_POSE_SIZE = 9
_OBJECT_SIZE = 12
_ARM = slice(0, STATE_SIZES["arm_positions_rad"])
_TOUCH_BEGIN = sum(list(STATE_SIZES.values())[: list(STATE_SIZES).index("finger_touch_n")])
_TOUCH = slice(_TOUCH_BEGIN, _TOUCH_BEGIN + STATE_SIZES["finger_touch_n"])
_HOLDING_N = 0.2  # as in configs/grasping.yaml
_MIN_SPREAD = 1e-2  # values that hardly change are not blown up


class ActionTransformer(nn.Module):
    """Reads tokens for robot state, command and images, and answers with one token per future action.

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
        self.cameras = tuple(config.get("cameras", ()))
        if self.uses_exact_poses and self.cameras:
            raise ValueError("a policy with images must not get exact object poses")
        sizes = {"state": STATE_SIZE + _HAND_POSE_SIZE}
        if self.uses_exact_poses:
            sizes["object"] = _OBJECT_SIZE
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
        if self.cameras:
            self.images = ImageEncoder(config["cameras"], width)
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
        values = {"state": torch.cat([batch["state"], position, axes(rotation)], dim=-1)}
        if self.uses_exact_poses:
            place, turn = batch["object_pose"][:, :3], quaternion_to_matrix(batch["object_pose"][:, 3:])
            back = rotation.transpose(-1, -2)
            seen = (back @ (place - position)[..., None]).squeeze(-1)
            values["object"] = torch.cat([place, seen, axes(back @ turn)], dim=-1)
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
        tokens = tokens + self.source
        if self.cameras:
            tokens = torch.cat([tokens, self.images(batch)], dim=1)
        memory = self.encoder(tokens)
        queries = self.queries.expand(len(tokens), -1, -1)
        return self.answer(self.decoder(queries, memory))

    def loss(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Mean absolute error of the scaled actions. Copies after the end of a move do not count."""
        relative = to_hand_frame(batch["actions"], batch["hand_position"], batch["hand_rotation"])
        error = (self(batch) - (relative - self.action_mean) / self.action_spread).abs().mean(-1)
        real = batch["is_real"]
        return (error * real).sum() / real.sum()

    @torch.no_grad()
    def predict(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Actions in the form `BenchEnv.step` takes, as batch x count x 15."""
        relative = self(batch) * self.action_spread + self.action_mean
        return to_world_frame(relative, batch["hand_position"], batch["hand_rotation"])


def disturb(batch: dict[str, torch.Tensor], joint_noise_rad: float) -> dict[str, torch.Tensor]:
    """Move the arm a little without changing the target actions, so they lead back to the path.

    A held object moves with the hand. This does not fit images, which would show the old pose.
    """
    share = torch.rand(len(batch["state"]), 1, device=batch["state"].device)
    change = share * joint_noise_rad * torch.randn_like(batch["state"][:, _ARM])
    motion = (batch["jacobian"] @ change[..., None]).squeeze(-1)
    turn = rotation_from_vector(motion[:, 3:])
    state = batch["state"].clone()
    state[:, _ARM] += change
    position = batch["hand_position"] + motion[:, :3]
    result = {**batch, "state": state, "hand_position": position, "hand_rotation": turn @ batch["hand_rotation"]}
    if "object_pose" in batch:
        held = batch["state"][:, _TOUCH].min(-1).values > _HOLDING_N
        pose = batch["object_pose"]
        offset = (turn @ (pose[:, :3] - batch["hand_position"])[..., None]).squeeze(-1)
        half = motion[:, 3:] / 2
        quaternion = _multiply(torch.cat([torch.ones_like(half[:, :1]), half], dim=-1), pose[:, 3:])
        moved = torch.cat([position + offset, torch.nn.functional.normalize(quaternion, dim=-1)], dim=-1)
        result["object_pose"] = torch.where(held[:, None], moved, pose)
    return result


def _multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Product of quaternions in the order w, x, y, z."""
    w, v = first[:, :1], first[:, 1:]
    a, b = second[:, :1], second[:, 1:]
    return torch.cat([w * a - (v * b).sum(-1, keepdim=True), w * b + a * v + torch.cross(v, b, dim=-1)], dim=-1)
