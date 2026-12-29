"""Training by behaviour cloning. Everything a later look at the run needs is written to its folder.

Files of a run: `run.json` (config, seed, git commit, model size, data), `training.csv` (loss,
learning rate, GPU memory, speed), `validation.csv` and `checkpoints/`.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from rivet.policy.model import ActionTransformer, blur, disturb
from rivet.policy.samples import PolicySamples

SCALE_SAMPLES = 20000  # used for mean and spread of all values
VALIDATION_SAMPLES = 1500  # spread evenly over the file; they stay in memory
TRAINING_COLUMNS = ("step", "loss", "learning_rate", "gpu_memory_mb", "samples_per_s", "seconds")
VALIDATION_COLUMNS = ("step", "loss", "training_loss")


def _git(*arguments: str) -> str:
    folder = Path(__file__).parent
    return subprocess.run(["git", *arguments], cwd=folder, capture_output=True, text=True).stdout.strip()


class _Table:
    """A CSV file that is continued if it exists. Rows after `last_step` are dropped first."""

    def __init__(self, path: Path, columns: tuple[str, ...], last_step: int) -> None:
        rows = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as file:
                rows = [row for row in csv.DictReader(file) if int(row["step"]) <= last_step]
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, columns)
        self._writer.writeheader()
        self._writer.writerows(rows)

    def add(self, *values: float) -> None:
        self._writer.writerow(dict(zip(self._writer.fieldnames, values, strict=True)))
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class Trainer:
    """Trains one model and keeps its run folder up to date."""

    def __init__(
        self,
        folder: Path,
        config: Mapping[str, Any],
        training: PolicySamples,
        validation: PolicySamples,
        command_size: int,
        device: str,
        workers: int = 0,
        finders: Mapping[str, Any] | None = None,
    ) -> None:
        """A run that already has a checkpoint in `folder` is continued. Its config must be the same.

        `finders` holds the content of the `finder.pt` files by camera. An image policy needs them to
        run, so they are kept in every checkpoint.
        """
        self._finders = finders
        self._folder = folder
        self._config = config
        self._settings = settings = config["training"]
        self._device = torch.device(device)
        torch.manual_seed(settings["seed"])
        self._loader = DataLoader(
            training,
            settings["batch_size"],
            shuffle=True,
            drop_last=True,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=self._device.type == "cuda",
        )
        self._validation_sample = self._evenly(validation)
        self._training_sample = self._evenly(training)
        self.model = ActionTransformer(config, command_size).to(self._device)
        self.average = ActionTransformer(config, command_size).to(self._device).eval()
        self._optimizer = torch.optim.AdamW(
            self.model.parameters(), settings["learning_rate"], weight_decay=settings["weight_decay"]
        )
        self._schedule = torch.optim.lr_scheduler.LambdaLR(self._optimizer, self._rate)
        self.step = 0
        self._command_size = command_size

        (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        latest = folder / "checkpoints" / "latest.pt"
        if latest.exists():
            self._load(latest)
        else:
            self.model.set_scale(self._some(training, SCALE_SAMPLES))
            self.average.load_state_dict(self.model.state_dict())
            self._describe(training, validation)
        self._training_table = _Table(folder / "training.csv", TRAINING_COLUMNS, self.step)
        self._validation_table = _Table(folder / "validation.csv", VALIDATION_COLUMNS, self.step)

    def run(self) -> None:
        """Train until the last step. The run can be stopped and continued at any time."""
        settings = self._settings
        batches = self._batches()
        begin = time.perf_counter()
        losses: list[torch.Tensor] = []
        while self.step < settings["steps"]:
            batch = next(batches)
            if settings["joint_noise_rad"]:
                batch = disturb(batch, settings["joint_noise_rad"])
            if "estimate_noise" in settings:
                batch = blur(batch, **settings["estimate_noise"])
            self.model.train()
            with self._mixed_precision():
                loss = self.model.loss(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"the loss is not finite at step {self.step}")
            self._optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), settings["gradient_limit"])
            self._optimizer.step()
            self._schedule.step()
            self.step += 1
            self._update_average()
            losses.append(loss.detach())

            if self.step % settings["log_every"] == 0:
                seconds = time.perf_counter() - begin
                speed = len(losses) * settings["batch_size"] / seconds
                value = torch.stack(losses).mean().item()
                rate = self._schedule.get_last_lr()[0]
                self._training_table.add(self.step, value, rate, self._gpu_memory_mb(), speed, seconds)
                losses, begin = [], time.perf_counter()
            if self.step % settings["validate_every"] == 0 or self.step == settings["steps"]:
                validation, training = self.validate()
                self._validation_table.add(self.step, validation, training)
                print(f"step {self.step:>6}  training {training:.4f}  validation {validation:.4f}", flush=True)
                begin = time.perf_counter()
            if self.step % settings["save_every"] == 0 or self.step == settings["steps"]:
                self._save()
        self._training_table.close()
        self._validation_table.close()

    @torch.no_grad()
    def validate(self) -> tuple[float, float]:
        """Loss of the averaged model on fixed validation samples and on fixed training samples."""
        return self._loss_of_average(self._validation_sample), self._loss_of_average(self._training_sample)

    def _loss_of_average(self, sample: Mapping[str, torch.Tensor]) -> float:
        count, size, total = len(sample["state"]), self._settings["batch_size"], 0.0
        for begin in range(0, count, size):
            batch = self._moved({key: values[begin : begin + size] for key, values in sample.items()})
            with self._mixed_precision():
                total += self.average.loss(batch).item() * len(batch["state"])
        return total / count

    def _rate(self, step: int) -> float:
        warmup, steps = self._settings["warmup_steps"], self._settings["steps"]
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, steps - warmup))))

    def _update_average(self) -> None:
        # A short memory at first, or the random start would stay in the average for long.
        decay = min(self._settings["average_decay"], (1 + self.step) / (10 + self.step))
        with torch.no_grad():
            for mean, value in zip(self.average.parameters(), self.model.parameters()):
                mean.lerp_(value, 1 - decay)

    def _batches(self) -> Iterator[dict[str, torch.Tensor]]:
        while True:
            for batch in self._loader:
                yield self._moved(batch)

    def _moved(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: values.to(self._device, non_blocking=True) for name, values in batch.items()}

    def _some(self, samples: PolicySamples, count: int) -> dict[str, torch.Tensor]:
        chosen = torch.randperm(len(samples))[:count].tolist()
        return self._moved(torch.utils.data.default_collate([samples[i] for i in chosen]))

    @staticmethod
    def _evenly(samples: PolicySamples) -> dict[str, torch.Tensor]:
        count = min(VALIDATION_SAMPLES, len(samples))
        chosen = [i * len(samples) // count for i in range(count)]
        return torch.utils.data.default_collate([samples[i] for i in chosen])

    def _mixed_precision(self) -> torch.autocast:
        return torch.autocast(self._device.type, torch.bfloat16, enabled=self._device.type == "cuda")

    def _gpu_memory_mb(self) -> float:
        return torch.cuda.max_memory_allocated() / 1e6 if self._device.type == "cuda" else 0.0

    def _describe(self, training: PolicySamples, validation: PolicySamples) -> None:
        parts = {name: sum(p.numel() for p in part.parameters()) for name, part in self.model.named_children()}
        parts["tokens"] = self.model.source.numel() + self.model.queries.numel()
        description = {
            "config": self._config,
            "command_size": self._command_size,
            "device": torch.cuda.get_device_name() if self._device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "git_commit": _git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(_git("status", "--porcelain")),
            "parameters": sum(parts.values()),
            "parameters_by_part": parts,
            "training_moves": len(training.infos),
            "training_samples": len(training),
            "validation_moves": len(validation.infos),
            "validation_samples": len(validation),
        }
        (self._folder / "run.json").write_text(json.dumps(description, indent=2), encoding="utf-8")

    def _save(self) -> None:
        state = {
            "step": self.step,
            "config": dict(self._config),
            "command_size": self._command_size,
            "finders": self._finders,
            "average": self.average.state_dict(),
            "model": self.model.state_dict(),
            "optimizer": self._optimizer.state_dict(),
            "schedule": self._schedule.state_dict(),
        }
        checkpoints = self._folder / "checkpoints"
        # Written under another name first, so an interruption never leaves a broken file.
        torch.save(state, checkpoints / "new.pt")
        (checkpoints / "new.pt").replace(checkpoints / "latest.pt")
        small = {key: state[key] for key in ("step", "config", "command_size", "finders", "average")}
        torch.save(small, checkpoints / f"step_{self.step:06d}.pt")

    def _load(self, path: Path) -> None:
        state = torch.load(path, map_location=self._device, weights_only=True)
        # How a policy is run and tested may change; what it was trained with may not.
        later = {"execution", "evaluation"}
        old, new = ({k: v for k, v in c.items() if k not in later} for c in (state["config"], self._config))
        if old != new:
            raise ValueError(f"{self._folder} was trained with another config; use another folder")
        self.step = state["step"]
        self.average.load_state_dict(state["average"])
        self.model.load_state_dict(state["model"])
        self._optimizer.load_state_dict(state["optimizer"])
        self._schedule.load_state_dict(state["schedule"])
