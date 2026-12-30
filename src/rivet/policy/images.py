"""Finds objects in camera images: where each kind is, which way it points, and how sure that is.

It learns from recorded images with the recorded object poses as answers. When it runs, it gets
nothing but an image.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional

from rivet.sim import ARM_JOINTS, MODELS_DIR

CELL = 4  # image pixels per cell of the answer, along each side
SPOTS = 4  # answers per kind; at most three copies of a kind lie on the bench
_GROUPS = 8


@dataclass(frozen=True)
class CameraView:
    """One camera at one moment."""

    position_m: np.ndarray
    rotation: np.ndarray
    """Columns are the right, up and backward direction of the image in the world."""
    focal_px: float
    size: tuple[int, int]
    """Width and height of the image in pixels."""

    def project(self, points_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (n x 2, right and down) of points in the world, and whether they are in the image."""
        right, up, back = ((points_m - self.position_m) @ self.rotation).T
        depth = np.where(back < -1e-6, -back, np.nan)
        width, height = self.size
        pixels = np.stack([width / 2 + self.focal_px * right / depth, height / 2 - self.focal_px * up / depth], -1)
        inside = (pixels >= 0).all(-1) & (pixels < [width, height]).all(-1)
        return pixels, inside

    def on_plane(self, pixels: np.ndarray, height_m: float) -> np.ndarray:
        """Points in the world where the lines of sight through pixels meet a level plane."""
        width, height = self.size
        right = (pixels[:, 0] - width / 2) / self.focal_px
        up = (height / 2 - pixels[:, 1]) / self.focal_px
        lines = np.stack([right, up, -np.ones(len(pixels))], -1) @ self.rotation.T
        return self.position_m + lines * ((height_m - self.position_m[2]) / lines[:, 2])[:, None]


class Cameras:
    """Computes the views of the wrist and overhead camera on its own copy of the scene."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        """`config` is the content of `configs/observation.yaml`."""
        self._model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "scenes" / "bench_tasks.xml"))
        self._data = mujoco.MjData(self._model)
        self._joints = [self._model.joint(name).qposadr[0] for name in ARM_JOINTS]
        self._config = config["cameras"]

    def view(self, camera: str, arm_positions_rad: np.ndarray) -> CameraView:
        """The view of a camera for given arm joint positions."""
        self._data.qpos[self._joints] = arm_positions_rad
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_camlight(self._model, self._data)
        number = self._model.camera(camera).id
        entry = self._config[camera]
        focal = entry["render_size"][1] / 2 / np.tan(np.radians(self._model.cam_fovy[number]) / 2)
        return CameraView(
            self._data.cam_xpos[number].copy(),
            self._data.cam_xmat[number].reshape(3, 3).copy(),
            focal,
            tuple(entry["image_size"]),
        )


@dataclass
class Findings:
    """Answers for a batch of images. All arrays are batch x kinds x spots (x 2), clearest spot first.

    More than one spot is of use for kinds with copies on the bench.
    """

    pixels: torch.Tensor
    direction: torch.Tensor
    """Unit vector at `order` times the angle of the object."""
    confidence: torch.Tensor
    """Share of the belief that is close to the spot, 0 to 1. Low if the object is not in the image.
    Copies share the belief among them."""


def _layer(before: int, after: int, stride: int = 1) -> nn.Sequential:
    convolution = nn.Conv2d(before, after, 3, stride=stride, padding=1, bias=False)
    return nn.Sequential(convolution, nn.GroupNorm(_GROUPS, after), nn.GELU())


class ObjectFinder(nn.Module):
    """A small network for one camera. For every kind and cell it gives a score, an offset and a direction."""

    def __init__(self, kinds: Sequence[str], channels: Sequence[int]) -> None:
        """`channels` holds the layer widths at 1/2, 1/4, 1/8 and 1/16 of the image size."""
        super().__init__()
        self.kinds = tuple(kinds)
        a, b, c, d = channels
        self.fine = nn.Sequential(_layer(3, a, 2), _layer(a, b, 2), _layer(b, b))
        self.middle = nn.Sequential(_layer(b, c, 2), _layer(c, c))
        self.coarse = nn.Sequential(_layer(c, d, 2), _layer(d, d), _layer(d, d))
        self.join_middle = _layer(c + d, c)
        self.join_fine = nn.Sequential(_layer(b + c, c), nn.Conv2d(c, 5 * len(self.kinds), 1))
        self.absent = nn.Linear(d, len(self.kinds))

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Log-belief (batch x kinds x cells + 1; the last entry means not in the image), offsets in cells
        and directions (both batch x kinds x 2 x rows x columns). Images are batch x height x width x 3."""
        fine = self.fine(images.permute(0, 3, 1, 2).float() / 127.5 - 1)
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        middle = self.join_middle(torch.cat([middle, functional.interpolate(coarse, scale_factor=2)], 1))
        answer = self.join_fine(torch.cat([fine, functional.interpolate(middle, scale_factor=2)], 1))
        answer = answer.unflatten(1, (len(self.kinds), 5)).float()
        scores = torch.cat([answer[:, :, 0].flatten(2), self.absent(coarse.mean((2, 3))).float()[..., None]], -1)
        return scores.log_softmax(-1), answer[:, :, 1:3], answer[:, :, 3:5]

    @torch.no_grad()
    def find(self, images: torch.Tensor) -> Findings:
        """The most likely spots of every kind."""
        belief, offset, direction = self(images)
        rows, columns = offset.shape[-2:]
        share = belief[..., :-1].exp().unflatten(-1, (rows, columns))
        down = torch.arange(rows, device=images.device)[None, None, :, None]
        right = torch.arange(columns, device=images.device)[None, None, None, :]
        centre = torch.stack(torch.broadcast_tensors(right, down), 2).float() + 0.5
        spots = []
        for _ in range(SPOTS):
            best = share.flatten(2).argmax(-1)
            near_row = (down - (best // columns)[..., None, None]).abs() <= 1
            near_column = (right - (best % columns)[..., None, None]).abs() <= 1
            near = near_row & near_column
            confidence = (share * near).sum((2, 3))
            weight = (share * near / confidence[..., None, None].clamp_min(1e-9))[:, :, None]
            pixels = ((centre + offset) * weight).sum((3, 4)) * CELL
            spots.append((pixels, functional.normalize((direction * weight).sum((3, 4)), dim=-1), confidence))
            share = share * ~near
        return Findings(*(torch.stack(values, 2) for values in zip(*spots)))

    def loss(self, images: torch.Tensor, answers: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Three errors: place (cross entropy), offset (cells) and direction (difference of unit vectors).

        `answers` holds, for up to n objects per image, `kind` (-1 for unused rows), `pixel` and
        `direction` (zero for kinds without a visible direction). Only objects inside the image are listed.
        """
        belief, offset, direction = self(images)
        rows, columns = offset.shape[-2:]
        batch, kinds = belief.shape[:2]
        used = answers["kind"] >= 0
        which, _ = used.nonzero(as_tuple=True)
        kind, spot = answers["kind"][used], answers["pixel"][used] / CELL
        toward = answers["direction"][used]
        down = torch.arange(rows, device=images.device) + 0.5
        right = torch.arange(columns, device=images.device) + 0.5
        away_x = spot[:, 0, None] - right  # objects x columns
        away_y = spot[:, 1, None] - down
        bump = torch.exp(-(away_y**2)[:, :, None]) * torch.exp(-(away_x**2)[:, None, :])
        bump = bump / bump.sum((1, 2), keepdim=True).clamp_min(1e-9)
        target = belief.new_zeros(batch * kinds, rows * columns + 1)
        target.index_add_(0, which * kinds + kind, functional.pad(bump.flatten(1), (0, 1)))
        total = target.sum(-1, keepdim=True)
        target[:, -1:] = (total == 0).float()
        target = target / target.sum(-1, keepdim=True)
        place = -(target * belief.flatten(0, 1)).sum(-1).mean()

        distance = torch.stack(
            [away_x[:, None, :].expand(-1, rows, -1), away_y[:, :, None].expand(-1, -1, columns)], 1
        )
        off = (offset[which, kind] - distance).abs().sum(1)
        turned = (direction[which, kind] - toward[..., None, None]).abs().sum(1)
        count = max(1, len(kind))
        visible = (toward.abs().sum(-1) > 0).float()
        return {
            "place": place,
            "offset": (off * bump).sum() / count,
            "direction": ((turned * bump).sum((1, 2)) * visible).sum() / visible.sum().clamp_min(1),
        }
