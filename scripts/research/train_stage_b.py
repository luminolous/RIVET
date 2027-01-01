"""Train the three image policies of stage B, one after the other, on the GPU. Plan: Section 5.

python scripts/research/train_stage_b.py
First it times 200 steps of each version alone and shows the expected hours and the memory used. The
trainings start only after a confirmation. Ctrl+C stops them; the same command then goes on from the last
checkpoint, and does not time again.
`--trial VERSION --steps 5` tries one version out on the CPU, in a folder of its own.
"""

import argparse
import csv
import gc
import json
import pickle
import sys
import time
from datetime import datetime
from unittest import mock

import torch
from image_policy import ImageSamples, ImageTransformer, _frozen_network, stage_b, vary_images, version_config
from study import DATA, _git, check_repository, load_config, results_folder, write_provenance

from rivet.policy import training as released
from rivet.policy.samples import CommandEncoder
from rivet.policy.training import Trainer
from rivet.tasks import load_layout

PLACE_COLUMNS = ("step", "place", "offset", "training_place", "training_offset")


class ImageTrainer(Trainer):
    """A `Trainer` for an `ImageTransformer`. All versions get the same batches and image changes.

    That holds for trainings without a break. One that goes on after a break draws new ones from there on;
    `starts.csv` shows every break. Version b also writes `places.csv`: how well the extra output tells places
    it has and has not seen. Its loss in `training.csv` includes that of the places; `validation.csv` holds
    the error of the actions alone for all versions.
    """

    def __init__(self, folder, config, training, validation, command_size, device, workers=0, keep=True):
        """Without `keep`, no checkpoint is written. That is for timing."""
        self._keep = keep
        self._places_table = None
        # The released trainer makes its model by this name.
        with mock.patch.object(released, "ActionTransformer", ImageTransformer):
            super().__init__(folder, config, training, validation, command_size, device, workers)
        if "places" in config:
            self._places_table = released._Table(folder / "places.csv", PLACE_COLUMNS, self.step)

    def run(self):
        # The versions use up different amounts of random numbers when they are made.
        torch.manual_seed(self._settings["seed"] + self.step)
        super().run()
        if self._places_table:
            self._places_table.close()
        if self._keep and not is_complete(self._folder, self.step):
            self._save()  # an earlier start was cut off while it saved the last step

    def validate(self):
        begin = time.perf_counter()
        result = super().validate()
        if self._places_table:
            samples = self._validation_sample, self._training_sample
            self._places_table.add(self.step, *(v for s in samples for v in self._place_errors(s)))
        self.validation_s = time.perf_counter() - begin
        return result

    @torch.no_grad()
    def _place_errors(self, sample):
        count, size, sums = len(sample["state"]), self._settings["batch_size"], [0.0, 0.0]
        for begin in range(0, count, size):
            batch = self._moved({key: values[begin : begin + size] for key, values in sample.items()})
            with self._mixed_precision():
                parts = self.average.place_errors(batch)
            sums = [s + parts[key].item() * len(batch["state"]) for s, key in zip(sums, ("place", "offset"))]
        return [s / count for s in sums]

    def _batches(self):
        for batch in super()._batches():
            yield vary_images(batch, self._settings["image_changes"])

    def _some(self, samples, count):
        # For mean and spread of the numbers; the images are not needed.
        chosen = torch.randperm(len(samples))[:count].tolist()
        return self._moved(torch.utils.data.default_collate([samples.numbers(i) for i in chosen]))

    def _save(self):
        if self._keep:
            super()._save()


def data_files():
    return [DATA / f"{split}.h5" for split in ("train", "validation")]


def make_trainer(version, folder, device, workers, keep=True, **changes):
    """A trainer for one version. `changes` replace training settings, for timing and trials."""
    config = version_config(version)
    config["training"].update(changes)
    encoder = CommandEncoder(load_layout(load_config("tasks")))
    training, validation = (ImageSamples(path, config, encoder) for path in data_files())
    return ImageTrainer(folder, config, training, validation, encoder.size, device, workers, keep)


def seconds_per_step(rows, skipped):
    """From the rows of a `training.csv`, without the first `skipped` steps."""
    steps = [0, *(int(row["step"]) for row in rows)]
    used = [(now - before, float(row["seconds"])) for before, now, row in zip(steps, steps[1:], rows) if now > skipped]
    return sum(seconds for _, seconds in used) / sum(count for count, _ in used)


def expected_hours(step_s, validation_s, settings):
    return (settings["steps"] * step_s + settings["steps"] / settings["validate_every"] * validation_s) / 3600


def free_memory():
    _frozen_network.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def time_versions(folder, versions, workers):
    """Train each version for a few steps, alone. Writes `timing.json`."""
    timing, settings, results = stage_b()["timing"], stage_b()["policy"]["training"], {}
    total = torch.cuda.get_device_properties(0).total_memory / 1e6
    for version in versions:
        free_memory()
        steps = timing["steps"]
        print(f"timing {steps} steps of version {version} ...", flush=True)
        trainer = make_trainer(version, folder / version, "cuda", workers, False, steps=steps, validate_every=steps)
        trainer.run()
        with (folder / version / "training.csv").open(newline="", encoding="utf-8") as file:
            step_s = seconds_per_step(list(csv.DictReader(file)), timing["skipped"])
        results[version] = {
            "seconds_per_step": step_s,
            "validation_s": trainer.validation_s,
            "expected_hours": expected_hours(step_s, trainer.validation_s, settings),
            "used_memory_mb": torch.cuda.max_memory_allocated() / 1e6,
            "reserved_memory_mb": torch.cuda.max_memory_reserved() / 1e6,
            "gpu_memory_mb": total,
        }
        del trainer
    free_memory()
    write_provenance(folder, data_files(), stage_b=stage_b(), workers=workers)
    (folder / "timing.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def show_timing(results):
    print("\nversion  ms per step  expected hours  memory reserved / GPU (MB)")
    for version, r in results.items():
        memory = f"{r['reserved_memory_mb']:.0f} / {r['gpu_memory_mb']:.0f}"
        print(f"{version:<9}{1000 * r['seconds_per_step']:<13.1f}{r['expected_hours']:<16.2f}{memory}")
        if r["reserved_memory_mb"] > 0.9 * r["gpu_memory_mb"]:
            print("         Little memory is left. Other programs may make it run out.")
    print(f"together {sum(r['expected_hours'] for r in results.values()):.1f} hours\n")


def train(version, folder, trainer, **details):
    """Run a training to its end, and note every start of it."""
    if not (folder / "provenance.json").exists():
        write_provenance(folder, data_files(), torch=torch.__version__, **details)
    with (folder / "starts.csv").open("a", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow([datetime.now().isoformat(timespec="seconds"), trainer.step, _git("rev-parse", "HEAD")])
    print(f"version {version} in {folder}, from step {trainer.step}", flush=True)
    started = time.monotonic()
    trainer.run()
    print(f"version {version} finished in {(time.monotonic() - started) / 60:.0f} min", flush=True)


def is_complete(folder, step):
    """Whether the checkpoint of a step is there and whole. A file that was cut off cannot be opened."""
    try:
        return torch.load(folder / "checkpoints" / f"step_{step:06d}.pt", weights_only=True)["step"] == step
    except (OSError, RuntimeError, EOFError, KeyError, pickle.UnpicklingError):
        return False


def last_step_done(folder, steps):
    """Whether a training is finished, and whether it has begun."""
    return is_complete(folder, steps), (folder / "checkpoints" / "latest.pt").exists()


def main():
    settings = stage_b()
    parser = argparse.ArgumentParser(description="Train the image policies of stage B")
    parser.add_argument("--workers", type=int, default=4, help="processes that read samples")
    parser.add_argument("--trial", choices=settings["versions"], help="try one version out on the CPU")
    parser.add_argument("--steps", type=int, default=5, help="only with --trial")
    args = parser.parse_args()
    check_repository(bool(args.trial))
    if args.trial:
        folder = results_folder("b", args.trial, trial=True)
        if folder.exists():
            raise SystemExit(f"{folder} exists already; it is never overwritten")
        changes = {"steps": args.steps, "log_every": 1, "validate_every": args.steps, "save_every": args.steps}
        train(args.trial, folder, make_trainer(args.trial, folder, "cpu", args.workers, **changes))
        return 0

    if not torch.cuda.is_available():
        raise SystemExit("no GPU found; the trainings of stage B need one")
    folders = {version: results_folder("b", version) for version in settings["versions"]}
    states = {version: last_step_done(folder, settings["policy"]["training"]["steps"]) for version, folder in folders.items()}
    left = [version for version, (finished, _) in states.items() if not finished]
    if not left:
        print("all versions are finished")
        return 0
    if any(finished or begun for finished, begun in states.values()):
        print(f"goes on with an earlier start; not finished: {', '.join(left)}")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        show_timing(time_versions(results_folder("b_timing", stamp), left, args.workers))
    if input(f"Start the trainings of {', '.join(left)}? Type yes: ").strip().lower() != "yes":
        print("nothing was trained")
        return 0
    for version in left:
        free_memory()
        trainer = make_trainer(version, folders[version], "cuda", args.workers)
        train(version, folders[version], trainer, stage_b=settings, workers=args.workers)
        del trainer
    print(f"all versions are finished; results in {results_folder('b')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
