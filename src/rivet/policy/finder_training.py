"""Training images with answers for `ObjectFinder`, and its training loop."""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rivet.control import HandKinematics
from rivet.data import DemonstrationDataset
from rivet.policy.images import Cameras, ObjectFinder

WRIST = "wrist_cam"
CHECKS = 384  # validation images that are looked at during the training


def kind_of(name: str, kinds: tuple[str, ...]) -> str:
    """The kind of an object. Copies are named after their kind, with a number."""
    base, _, number = name.rpartition("_")
    kind = base if number.isdigit() else name
    if kind not in kinds:
        raise ValueError(f"unknown object {name}")
    return kind


def direction_code(angle_rad: np.ndarray, order: int) -> np.ndarray:
    """Unit vector that is the same for all angles that look the same. Zero if `order` is 0."""
    if not order:
        return np.zeros((*np.shape(angle_rad), 2))
    return np.stack([np.cos(order * angle_rad), np.sin(order * angle_rad)], -1)


class FinderSamples:
    """Images of one camera, and where the objects are in them.

    The overhead camera looks for the place of an object on the bench, also while it is carried. The
    wrist camera looks for the object itself and gives its direction relative to the hand.
    """

    def __init__(
        self, path: Path, camera: str, config: Mapping[str, Any], observation: Mapping[str, Any]
    ) -> None:
        """`config` is the content of `configs/finder.yaml`, `observation` of `configs/observation.yaml`."""
        self.camera = camera
        self.kinds = tuple(config["symmetry"])
        self._order = [config["symmetry"][kind] for kind in self.kinds]
        self.data = DemonstrationDataset(path, 1, exact_poses=True, cameras=[camera])
        self._cameras = Cameras(observation)
        self._hand = HandKinematics()
        self._object_kinds = [
            np.array([self.kinds.index(kind_of(name, self.kinds)) for name in info["objects"]])
            for info in self.data.infos
        ]
        self.starts = np.cumsum([0, *(self.data.length(i) for i in range(len(self.data.infos)))])
        self.most_objects = max(len(kinds) for kinds in self._object_kinds)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        """`image`, and up to `most_objects` rows of `kind`, `pixel` and `direction`."""
        sample = self.data[index]
        kinds = self._object_kinds[sample["episode"]]
        pixels, inside, angles = self.answers(sample["arm_positions_rad"], sample["object_poses"])
        kind = np.full(self.most_objects, -1)
        pixel, direction = np.zeros((2, self.most_objects, 2), np.float32)
        for row in np.flatnonzero(inside):
            kind[row], pixel[row] = kinds[row], pixels[row]
            direction[row] = direction_code(angles[row], self._order[kinds[row]])
        return {"image": sample[self.camera].copy(), "kind": kind, "pixel": pixel, "direction": direction}

    def answers(self, arm: np.ndarray, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixels of all objects, whether they are in the image, and their angles."""
        w, x, y, z = poses[:, 3:].T
        ahead = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
        points = poses[:, :3].astype(float)
        if self.camera == WRIST:
            ahead = ahead @ self._hand.pose(arm)[1]
        else:
            points[:, 2] = 0.0
        pixels, inside = self._cameras.view(self.camera, arm).project(points)
        return pixels, inside, np.arctan2(ahead[:, 1], ahead[:, 0])


def change_images(batch: dict[str, torch.Tensor], shift: int, brightness: float, contrast: float) -> None:
    """Shift images together with their answers and change the light, in place."""
    images = batch["image"]
    count, height, width = images.shape[:3]
    right, down = torch.randint(-shift, shift + 1, (2, count, 1))
    rows = (torch.arange(height) + down).clamp(0, height - 1)
    columns = (torch.arange(width) + right).clamp(0, width - 1)
    images = images[torch.arange(count)[:, None, None], rows[:, :, None], columns[:, None, :]].float()
    batch["pixel"] = batch["pixel"] - torch.stack([right, down], -1)
    outside = (batch["pixel"] < 0).any(-1) | (batch["pixel"] >= torch.tensor([width, height])).any(-1)
    batch["kind"] = torch.where(outside, -1, batch["kind"])
    middle = images.mean((1, 2, 3), keepdim=True)
    light, spread = 1 + torch.tensor([brightness, contrast])[:, None] * (2 * torch.rand(2, count) - 1)
    images = (images - middle) * spread[:, None, None, None] + middle * light[:, None, None, None]
    batch["image"] = images.clamp(0, 255)


def train_finder(folder: Path, config: Mapping[str, Any], training: FinderSamples, validation: FinderSamples) -> None:
    """Train on the CPU. Writes `run.json`, `training.csv`, `validation.csv` and `finder.pt`."""
    settings, camera = config["training"], training.camera
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    model = ObjectFinder(training.kinds, config["channels"])
    average = ObjectFinder(training.kinds, config["channels"]).eval()
    average.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), settings["learning_rate"], weight_decay=settings["weight_decay"])
    collate = torch.utils.data.default_collate
    checks = collate([validation[i] for i in np.linspace(0, len(validation) - 1, CHECKS).astype(int)])
    steps, size = settings["steps"], settings["batch_size"]
    early = round(settings["early_share"] * size)
    folder.mkdir(parents=True, exist_ok=True)
    count = sum(p.numel() for p in model.parameters())
    description = {"config": config, "camera": camera, "parameters": count, "device": "cpu", "torch": torch.__version__}
    (folder / "run.json").write_text(json.dumps(description, indent=2), encoding="utf-8")
    weights = {"place": 1.0, "offset": settings["offset_weight"], "direction": settings["direction_weight"]}

    with (
        (folder / "training.csv").open("w", newline="", encoding="utf-8") as training_file,
        (folder / "validation.csv").open("w", newline="", encoding="utf-8") as validation_file,
    ):
        log, check = csv.writer(training_file), csv.writer(validation_file)
        log.writerow(["step", *weights, "learning_rate", "samples_per_s"])
        check.writerow(["step", *weights])
        begin, sums = time.perf_counter(), dict.fromkeys(weights, 0.0)
        for step in range(1, steps + 1):
            warm = min(1.0, step / settings["warmup_steps"])
            rate = settings["learning_rate"] * warm * 0.5 * (1 + math.cos(math.pi * (step - 1) / steps))
            optimizer.param_groups[0]["lr"] = rate
            moves = rng.integers(len(training.starts) - 1, size=early)
            indices = [*rng.integers(len(training), size=size - early)]
            indices += [*(training.starts[moves] + rng.integers(settings["early_steps"], size=early))]
            batch = collate([training[int(i)] for i in indices])
            change_images(batch, settings["shift_pixels"][camera], settings["brightness"], settings["contrast"])
            parts = model.loss(batch["image"], batch)
            optimizer.zero_grad(set_to_none=True)
            sum(weights[name] * value for name, value in parts.items()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            decay = min(settings["average_decay"], (1 + step) / (10 + step))
            with torch.no_grad():
                for mean, value in zip(average.parameters(), model.parameters()):
                    mean.lerp_(value, 1 - decay)
            for name, value in parts.items():
                sums[name] += value.item() / settings["log_every"]
            if step % settings["log_every"] == 0:
                speed = size * settings["log_every"] / (time.perf_counter() - begin)
                log.writerow([step, *(round(v, 5) for v in sums.values()), rate, round(speed, 1)])
                training_file.flush()
                begin, sums = time.perf_counter(), dict.fromkeys(weights, 0.0)
            if step % settings["validate_every"] == 0 or step == steps:
                means = dict.fromkeys(weights, 0.0)
                for i in range(0, CHECKS, 64):
                    part = {key: values[i : i + 64] for key, values in checks.items()}
                    with torch.no_grad():
                        for name, value in average.loss(part["image"], part).items():
                            means[name] += value.item() * 64 / CHECKS
                check.writerow([step, *(round(v, 5) for v in means.values())])
                validation_file.flush()
                shown = "  ".join(f"{name} {value:.3f}" for name, value in means.items())
                print(f"step {step:>6}  {shown}", flush=True)
                state = {"kinds": training.kinds, "channels": config["channels"], "camera": camera, "step": step}
                state |= {"symmetry": dict(config["symmetry"]), "model": average.state_dict()}
                torch.save(state, folder / "finder.pt")
                begin = time.perf_counter()


def load_finder(path: Path) -> ObjectFinder:
    """The averaged network of a run, ready for `find`."""
    return build_finder(torch.load(path, map_location="cpu", weights_only=True))


def build_finder(state: Mapping[str, Any]) -> ObjectFinder:
    """A network from the content of a `finder.pt` file."""
    model = ObjectFinder(state["kinds"], state["channels"]).eval()
    model.load_state_dict(state["model"])
    return model
