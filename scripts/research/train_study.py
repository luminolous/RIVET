"""Train one policy of stage A on a wrong reading of the object's place.

Run from any folder:
python scripts/research/train_study.py --error 0|40 [--speeds] --seed 0 [--joint-noise 0.02] [--threads 6]
    [--part a|check_2] [--trial --steps 50]
A finished or broken run is never continued or overwritten. `--trial` allows uncommitted changes and other
step counts, and writes to a folder of its own.
"""

import argparse
import sys
import time

import numpy as np
import torch
from sight import direction_bank, shift_far
from study import DATA, check_repository, load_config, policy_config, results_folder, run_name, study, write_provenance

from rivet.policy.samples import CommandEncoder, PolicySamples
from rivet.policy.training import Trainer
from rivet.tasks import load_layout


class StudySamples(PolicySamples):
    """Samples that also tell which move they belong to."""

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        return {**sample, "move": self._data.locate(int(self._indices[index]))[0]}


class StudyTrainer(Trainer):
    """A `Trainer` whose policy reads a wrong place. All conditions of a seed get the same batches and directions."""

    def __init__(self, folder, config, training, validation, command_size):
        if folder.exists():
            raise SystemExit(f"{folder} exists already; it is never continued or overwritten")
        sight, self._seed = config["sight"], config["training"]["seed"]
        self._error_m, self._near_m = sight["error_m"], sight["near_m"]
        banks = [(self._seed, training), (self._seed + 1_000_000, validation)]
        self._banks = [torch.as_tensor(direction_bank(s, len(d.infos), sight["directions"])) for s, d in banks]
        self._picks = torch.Generator().manual_seed(self._seed)
        super().__init__(folder, config, training, validation, command_size, "cpu")
        self._training_sample = self._wrong(self._training_sample, self._banks[0], fixed=True)
        self._validation_sample = self._wrong(self._validation_sample, self._banks[1], fixed=True)

    def run(self):
        # Models with and without speeds use up different amounts of random numbers when they are made.
        torch.manual_seed(self._seed)
        super().run()

    def _wrong(self, batch, bank, fixed=False):
        count = len(batch["move"])
        # Drawn without an error too, so that all conditions stay in step.
        pick = torch.zeros(count, dtype=torch.long)
        if not fixed:
            pick = torch.randint(bank.shape[1], (count,), generator=self._picks)
        offset = self._error_m * bank[batch["move"], pick]
        return {**batch, "object_pose": shift_far(batch["object_pose"], batch["hand_position"], offset, self._near_m)}

    def _batches(self):
        for batch in super()._batches():
            yield self._wrong(batch, self._banks[0])

    def _some(self, samples, count):
        torch.manual_seed(self._seed)
        return self._wrong(super()._some(samples, count), self._banks[0], fixed=True)


def make_samples(path, config):
    encoder = CommandEncoder(load_layout(load_config("tasks")))
    return StudySamples(path, config, encoder), encoder


def main():
    settings = study()
    errors = {round(e * 1000): e for e in settings["conditions"]["error_m"]}
    parser = argparse.ArgumentParser(description="Train a policy of stage A")
    parser.add_argument("--error", type=int, choices=errors, required=True, help="mm")
    parser.add_argument("--speeds", action="store_true", help="the policy reads joint speeds")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--joint-noise", type=float, help="rad; only by the rule of check 2")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--part", choices=("a", "check_2"), default="a")
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--steps", type=int, help="only with --trial")
    args = parser.parse_args()
    check_repository(args.trial)
    allowed = {"a": settings["conditions"]["seeds"], "check_2": [settings["checks"]["technical_seed"]]}[args.part]
    if args.seed not in allowed:
        parser.error(f"the seeds of {args.part} are {allowed}")
    if args.joint_noise not in (None, settings["checks"]["fallback_joint_noise_rad"]):
        parser.error("the plan knows no such joint noise")
    if args.steps and not args.trial:
        parser.error("--steps needs --trial")

    torch.set_num_threads(args.threads)
    config = policy_config(errors[args.error], args.speeds, args.seed, args.joint_noise)
    if args.steps:
        config["training"].update(steps=args.steps, save_every=args.steps, validate_every=args.steps, log_every=10)
    name = run_name(errors[args.error], args.speeds, args.seed) + ("_joint_noise" if args.joint_noise else "")
    folder = results_folder(args.part, name, trial=args.trial)
    files = [DATA / f"{split}.h5" for split in ("train", "validation")]
    (training, encoder), (validation, _) = (make_samples(path, config) for path in files)
    started = time.monotonic()
    trainer = StudyTrainer(folder, config, training, validation, encoder.size)
    write_provenance(folder, files, threads=args.threads, numpy=np.__version__, torch=torch.__version__)
    print(f"{folder}, {len(training)} samples", flush=True)
    trainer.run()
    print(f"finished in {(time.monotonic() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
