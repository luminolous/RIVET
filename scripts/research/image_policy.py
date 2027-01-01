"""The image policies of stage B: what they read, what they learn from, and how they run. Plan: Section 5.

The network that learns from scratch and the changes of the images are those of `policy_fetch`, as they
were at d51faed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from study import REPOSITORY, load_config
from torch import nn
from torch.nn import functional

from rivet.control import HandKinematics
from rivet.data import DemonstrationDataset
from rivet.envs import STATE_SIZES
from rivet.policy.execution import Policy
from rivet.policy.finder_training import FinderSamples
from rivet.policy.geometry import axes
from rivet.policy.images import CELL, ObjectFinder
from rivet.policy.model import ActionTransformer
from rivet.policy.samples import CommandEncoder, join_state

SHRINK = 16  # image pixels per token, along each side
_CHANNELS = (32, 64, 128, 256)
_GROUPS = 8
_PRETRAINED_SIZE = 384
_MEAN, _SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # preprocessor_config.json of DINOv2


def stage_b() -> dict[str, Any]:
    """The content of `configs/research/r1_b.yaml`."""
    return load_config("research/r1_b")


def version_config(version: str) -> dict[str, Any]:
    """The full configuration of one version."""
    settings = stage_b()
    config = {**settings["policy"], **settings["versions"][version], "version": version}
    if "places" in config:
        config["places"] = {**config["places"], "kinds": list(load_config("finder")["symmetry"])}
    return config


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
    """Turns the images of all cameras into tokens. The cameras share one network, which learns from scratch.

    Each token stands for a square of the image. A learned vector tells which camera and square it is.
    """

    def __init__(self, cameras: Mapping[str, Sequence[int]], width: int) -> None:
        """`cameras` gives the image size of every camera as [width, height] in pixels."""
        super().__init__()
        self.cameras = {name: tuple(size) for name, size in cameras.items()}
        for name, size in self.cameras.items():
            if any(side % SHRINK for side in size):
                raise ValueError(f"the image size of {name} must be a multiple of {SHRINK}")
        self.network = self._make_network(width)
        self.squares = nn.ParameterDict(
            {
                name: nn.Parameter(0.02 * torch.randn(w // SHRINK * (h // SHRINK), width))
                for name, (w, h) in self.cameras.items()
            }
        )

    def _make_network(self, width: int) -> nn.Module:
        first = nn.Sequential(
            nn.Conv2d(3, _CHANNELS[0], 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(_GROUPS, _CHANNELS[0]),
            nn.GELU(),
        )
        blocks = [_Block(before, after) for before, after in pairwise(_CHANNELS)]
        return nn.Sequential(first, *blocks, nn.Conv2d(_CHANNELS[-1], width, 1))

    def _read(self, name: str, image: torch.Tensor) -> torch.Tensor:
        """Batch x tokens x width, row by row, for images as batch x 3 x height x width, 0 to 255."""
        return self.network(image / 127.5 - 1).flatten(2).transpose(1, 2)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Tokens of every camera as batch x tokens x width. Images are batch x height x width x 3, 0 to 255."""
        tokens = {}
        for name, (width, height) in self.cameras.items():
            if batch[name].shape[1:] != (height, width, 3):
                raise ValueError(f"{name} must be {height} x {width} x 3, not {tuple(batch[name].shape[1:])}")
            tokens[name] = self._read(name, batch[name].permute(0, 3, 1, 2).float()) + self.squares[name]
        return tokens


@cache
def _frozen_network(folder: str, sha256: str, device: str) -> nn.Module:
    from transformers import Dinov2Model

    path = REPOSITORY / folder
    with (path / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != sha256:
            raise ValueError(f"{path} does not hold the encoder that the config names")
    return Dinov2Model.from_pretrained(path, local_files_only=True).requires_grad_(False).eval().to(device)


class PretrainedEncoder(ImageEncoder):
    """As `ImageEncoder`, but a frozen DINOv2 reads the images. Only a linear layer and the squares learn.

    The frozen network is not a part of this module, so it is neither trained nor averaged nor saved.
    """

    def __init__(self, cameras: Mapping[str, Sequence[int]], width: int, config: Mapping[str, Any]) -> None:
        super().__init__(cameras, width)
        self._config = config

    def _make_network(self, width: int) -> nn.Module:
        return nn.Linear(_PRETRAINED_SIZE, width)

    def _read(self, name: str, image: torch.Tensor) -> torch.Tensor:
        width, height = self._config["image_sizes"][name]
        frozen = _frozen_network(self._config["folder"], self._config["sha256"], str(image.device))
        mean, spread = (image.new_tensor(values)[:, None, None] for values in (_MEAN, _SPREAD))
        with torch.no_grad():
            image = functional.interpolate(image, (height, width), mode="bicubic", antialias=True).clamp(0, 255)
            seen = frozen((image / 255 - mean) / spread).last_hidden_state[:, 1:]  # the first token is no square
        return self.network(seen)


class PlaceHead(ObjectFinder):
    """Tells from the tokens of one camera in which square each kind lies, and where in it.

    It has no answer for the direction. The loss is that of `ObjectFinder`, with squares as cells.
    """

    def __init__(self, kinds: Sequence[str], width: int, size: Sequence[int]) -> None:
        nn.Module.__init__(self)  # without the network of an ObjectFinder
        self.kinds = tuple(kinds)
        self._shape = size[1] // SHRINK, size[0] // SHRINK
        self.squares = nn.Linear(width, 3 * len(self.kinds))
        self.absent = nn.Linear(width, len(self.kinds))

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        answer = self.squares(tokens).float().transpose(1, 2).unflatten(1, (len(self.kinds), 3))
        scores = torch.cat([answer[:, :, 0], self.absent(tokens.mean(1)).float()[..., None]], -1)
        offset = answer[:, :, 1:].unflatten(-1, self._shape)
        return scores.log_softmax(-1), offset, torch.zeros_like(offset)

    def loss(self, tokens: torch.Tensor, answers: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """`answers` holds `kind` and `pixel`, see `ObjectFinder.loss`."""
        pixel = answers["pixel"] * (CELL / SHRINK)
        parts = super().loss(tokens, {"kind": answers["kind"], "pixel": pixel, "direction": torch.zeros_like(pixel)})
        return {"place": parts["place"], "offset": parts["offset"]}


class ImageTransformer(ActionTransformer):
    """An `ActionTransformer` that reads the images themselves instead of an estimate of the object's place."""

    def __init__(self, config: Mapping[str, Any], command_size: int) -> None:
        if config["exact_poses"]:
            raise ValueError("a policy with images must not get exact object poses")
        super().__init__(config, command_size)
        width, cameras = config["model"]["width"], config["cameras"]
        del self.readers["object"], self.object_mean, self.object_spread
        self.source = nn.Parameter(0.02 * torch.randn(len(self.readers), width))
        if "pretrained" in config:
            self.images = PretrainedEncoder(cameras, width, config["pretrained"])
        else:
            self.images = ImageEncoder(cameras, width)
        # Made last, so that versions a and b start from the same weights.
        if "places" in config:
            self._place_weights = config["places"]
            self.places = nn.ModuleDict(
                {name: PlaceHead(config["places"]["kinds"], width, size) for name, size in cameras.items()}
            )

    def values(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The numbers the model reads, before they are scaled."""
        state = batch["state"][:, self._columns]
        return {"state": torch.cat([state, batch["hand_position"], axes(batch["hand_rotation"])], dim=-1)}

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Scaled actions relative to the hand, as batch x count x 15."""
        seen = batch["tokens"] if "tokens" in batch else self.images(batch)
        state = (self.values(batch)["state"] - self.state_mean) / self.state_spread
        inputs = {"state": state, "command": batch["command"]}
        tokens = torch.stack([self.readers[name](inputs[name]) for name in self.readers], dim=1) + self.source
        memory = self.encoder(torch.cat([tokens, *seen.values()], dim=1))
        return self.answer(self.decoder(self.queries.expand(len(tokens), -1, -1), memory))

    def loss(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """The error of the actions. While the model trains, version b adds that of the places."""
        tokens = self.images(batch)
        loss = super().loss({**batch, "tokens": tokens})
        if self.training and hasattr(self, "places"):
            parts = self._place_errors(tokens, batch)
            places = parts["place"] + self._place_weights["offset_weight"] * parts["offset"]
            loss = loss + self._place_weights["loss_weight"] * places
        return loss

    def place_errors(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Errors of the extra output: `place` (cross entropy) and `offset` (squares), mean of the cameras."""
        return self._place_errors(self.images(batch), batch)

    def _place_errors(
        self, tokens: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        parts = [
            head.loss(tokens[name], {"kind": batch[f"{name}/kind"], "pixel": batch[f"{name}/pixel"]})
            for name, head in self.places.items()
        ]
        return {key: torch.stack([part[key] for part in parts]).mean() for key in parts[0]}


def vary_images(batch: Mapping[str, torch.Tensor], config: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Shift every image a little and change its brightness and contrast. Places in it shift along.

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
        result[name] = ((images - middle) * contrast + middle * brightness).clamp(0, 255)
        if f"{name}/pixel" in batch:
            pixel = batch[f"{name}/pixel"] - torch.stack([right, down], -1)
            outside = ((pixel < 0) | (pixel >= pixel.new_tensor([width, height]))).any(-1)
            result[f"{name}/pixel"] = pixel
            result[f"{name}/kind"] = torch.where(outside, -1, batch[f"{name}/kind"])
    return result


def find_places(path: Path, camera: str) -> dict[str, np.ndarray]:
    """Where the objects are in all images of a file: samples x objects of `kind` (-1: not seen) and `pixel`.

    They come from the recorded poses. They are answers to learn from, never an input.
    """
    finder = FinderSamples(path, camera, load_config("finder"), load_config("observation"))
    kind = np.full((len(finder), finder.most_objects), -1)
    pixel = np.zeros((len(finder), finder.most_objects, 2), np.float32)
    for index in range(len(finder)):
        sample = finder.data.numbers(index)
        pixels, inside, _ = finder.answers(sample["arm_positions_rad"], sample["object_poses"])
        rows = np.flatnonzero(inside)
        kind[index, rows] = finder._object_kinds[sample["episode"]][rows]
        pixel[index, rows] = pixels[rows]
    return {"kind": kind, "pixel": pixel}


class ImageSamples:
    """Recorded moves for a policy that reads images. Exact poses are never part of a sample."""

    def __init__(self, path: Path, config: Mapping[str, Any], encoder: CommandEncoder) -> None:
        self._cameras = tuple(config["cameras"])
        self._data = DemonstrationDataset(path, config["action_count"], tasks=config["tasks"], cameras=self._cameras)
        self.infos = self._data.infos
        kinematics = HandKinematics()
        poses = [kinematics.pose(arm) for arm in self._data.all_states("arm_positions_rad")]
        self._positions = np.array([position for position, _ in poses], np.float32)
        self._rotations = np.array([rotation for _, rotation in poses], np.float32)
        # As in `policy_fetch`: what the command says, which for tidy names neither object nor place.
        self._commands = [encoder.encode(i["task"], i["command_kind"], i["command_place"]) for i in self.infos]
        first = config["training"]["first_steps"]
        self._first_steps, self._first_weight = first["count"], first["weight"]
        self._places = {}
        if "places" in config:
            self._places = {camera: find_places(path, camera) for camera in self._cameras}
            if any(len(places["kind"]) != len(self._data) for places in self._places.values()):
                raise ValueError("places need the moves of all tasks")

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        sample = self._data[index]
        result = self._prepare(index, sample)
        # A copy, because torch wants arrays it may write to.
        result |= {camera: sample[camera].copy() for camera in self._cameras}
        for camera, places in self._places.items():
            result |= {f"{camera}/{key}": values[index] for key, values in places.items()}
        return result

    def numbers(self, index: int) -> dict[str, np.ndarray]:
        """A sample without its images. This is much faster."""
        return self._prepare(index, self._data.numbers(index))

    def _prepare(self, index: int, sample: Mapping[str, Any]) -> dict[str, np.ndarray]:
        episode, step = self._data.locate(index)
        return {
            "state": join_state({name: sample[name] for name in STATE_SIZES}),
            "hand_position": self._positions[index],
            "hand_rotation": self._rotations[index],
            "command": self._commands[episode],
            "actions": sample["actions"],
            "is_real": sample["is_real"],
            "weight": np.float32(self._first_weight if step < self._first_steps else 1.0),
        }


class PlainEyes:
    """Hands the images of the cameras to the policy as they are. Takes the place of `Eyes` in a `Policy`."""

    is_done = is_new_move = False

    def __init__(self, cameras: Sequence[str]) -> None:
        self._cameras = tuple(cameras)

    def start(self, *command: Any) -> None:
        pass

    def finish(self) -> None:
        pass

    def look(self, observation: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {camera: observation[camera] for camera in self._cameras}


def load_image_model(path: Path) -> tuple[ImageTransformer, dict[str, Any], int]:
    """The averaged model of a checkpoint without its extra output, its config and its training step."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = ImageTransformer(state["config"], state["command_size"]).eval()
    model.load_state_dict(state["average"])
    if hasattr(model, "places"):
        del model.places
    return model, state["config"], state["step"]


def make_image_policy(model: ImageTransformer, config: Mapping[str, Any], encoder: CommandEncoder) -> Policy:
    """A `Policy` for `run_scene`. It sees what the cameras see and nothing else of the objects."""
    return Policy(model, config, encoder, eyes=PlainEyes(config["cameras"]))
