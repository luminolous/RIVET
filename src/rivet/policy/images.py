"""Reads camera images: a small network, and random changes that make training harder to memorise."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.nn import functional

SHRINK = 16  # image pixels per token, along each side
_CHANNELS = (32, 64, 128, 256)
_GROUPS = 8


class _Block(nn.Module):
    """Two convolutions with a shortcut. Halves the size of the image."""

    def __init__(self, before: int, after: int) -> None:
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(before, after, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_GROUPS, after),
            nn.GELU(),
            nn.Conv2d(after, after, 3, padding=1, bias=False),
            nn.GroupNorm(_GROUPS, after),
        )
        self.shortcut = nn.Conv2d(before, after, 1, stride=2, bias=False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return functional.gelu(self.path(image) + self.shortcut(image))


class ImageEncoder(nn.Module):
    """Turns the images of all cameras into tokens. The cameras share one network.

    Each token stands for a square of the image. A learned vector tells which camera and square it is.
    """

    def __init__(self, cameras: Mapping[str, tuple[int, int]], width: int) -> None:
        """`cameras` gives the image size of every camera as [width, height] in pixels."""
        super().__init__()
        self.cameras = {name: tuple(size) for name, size in cameras.items()}
        for name, size in self.cameras.items():
            if any(side % SHRINK for side in size):
                raise ValueError(f"the image size of {name} must be a multiple of {SHRINK}")
        first = nn.Sequential(
            nn.Conv2d(3, _CHANNELS[0], 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(_GROUPS, _CHANNELS[0]),
            nn.GELU(),
        )
        blocks = [_Block(before, after) for before, after in zip(_CHANNELS, _CHANNELS[1:])]
        self.network = nn.Sequential(first, *blocks, nn.Conv2d(_CHANNELS[-1], width, 1))
        self.squares = nn.ParameterDict(
            {
                name: nn.Parameter(0.02 * torch.randn(w // SHRINK * (h // SHRINK), width))
                for name, (w, h) in self.cameras.items()
            }
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Tokens of all cameras as batch x tokens x width. Images are batch x height x width x 3, 0 to 255."""
        tokens = []
        for name, (width, height) in self.cameras.items():
            if batch[name].shape[1:] != (height, width, 3):
                raise ValueError(f"{name} must be {height} x {width} x 3, not {tuple(batch[name].shape[1:])}")
            image = batch[name].permute(0, 3, 1, 2).float() / 127.5 - 1
            tokens.append(self.network(image).flatten(2).transpose(1, 2) + self.squares[name])
        return torch.cat(tokens, dim=1)


def vary_images(batch: Mapping[str, torch.Tensor], config: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Shift every image a little and change its brightness and contrast.

    `config` holds `shift_pixels` for every camera, `brightness` and `contrast` as largest shares.
    """
    result = dict(batch)
    for name, largest in config["shift_pixels"].items():
        images = batch[name]
        count, height, width = images.shape[:3]
        device = images.device
        down, right = torch.randint(-largest, largest + 1, (2, count, 1), device=device)
        rows = (torch.arange(height, device=device) + down).clamp(0, height - 1)
        columns = (torch.arange(width, device=device) + right).clamp(0, width - 1)
        which = torch.arange(count, device=device)[:, None, None]
        images = images[which, rows[:, :, None], columns[:, None, :]].float()
        spread = torch.rand(2, count, 1, 1, 1, device=device) * 2 - 1
        middle = images.mean(dim=(1, 2, 3), keepdim=True)
        contrast, brightness = 1 + config["contrast"] * spread[0], 1 + config["brightness"] * spread[1]
        images = (images - middle) * contrast + middle * brightness
        result[name] = images.clamp(0, 255)
    return result
