"""Train one policy of study R2 on the CPU.

Run from any folder, usually through r2_run.py:
python scripts/research/r2_train.py --sight exact|finders [--speeds] --seed 10 [--part main|check|check_joint_noise]
    [--threads 6] [--trial --steps 50]
The joint error of the main trainings follows from the technical check. What a training prints goes to a log
file, because nobody looks at results before all policies are evaluated.
"""

import argparse
import sys

import numpy as np
import torch
from r2_data import finder_states, load_moves
from r2_study import (
    SIGHTS,
    TrainingState,
    decided_joint_noise,
    policy_config,
    quiet,
    results,
    run_name,
    settings,
    write_provenance,
)
from study import DATA, check_repository, load_config
from train_study import StudySamples, StudyTrainer

from rivet.policy.samples import CommandEncoder, PolicySamples
from rivet.policy.training import Trainer
from rivet.tasks import load_layout


class FinderTrainer(Trainer):
    """A `Trainer` for policies with finders. Both policies of a pair get the same batches and noise."""

    def __init__(self, folder, config, training, validation, command_size, finders):
        if folder.exists():
            raise SystemExit(f"{folder} exists already; it is never continued or overwritten")
        self._seed = config["training"]["seed"]
        super().__init__(folder, config, training, validation, command_size, "cpu", finders=finders)

    def run(self):
        # Models with and without speeds use up different amounts of random numbers when they are made.
        torch.manual_seed(self._seed)
        super().run()

    def _some(self, samples, count):
        torch.manual_seed(self._seed)
        return super()._some(samples, count)


def command_encoder():
    return CommandEncoder(load_layout(load_config("tasks")))


def make_samples(path, config, estimates=None):
    """Samples of one file for either kind of sight. Finders need the file with their `estimates`."""
    if config["exact_poses"]:
        return StudySamples(path, config, command_encoder())
    symmetry = load_config("finder")["symmetry"]
    return PolicySamples(path, config, command_encoder(), moves=load_moves(estimates), symmetry=symmetry)


def make_trainer(folder, config, training, validation):
    size = command_encoder().size
    if config["exact_poses"]:
        return StudyTrainer(folder, config, training, validation, size)
    return FinderTrainer(folder, config, training, validation, size, finder_states())


def main():
    whole = settings()
    parser = argparse.ArgumentParser(description="Train a policy of study R2")
    parser.add_argument("--sight", choices=SIGHTS, required=True)
    parser.add_argument("--speeds", action="store_true", help="the policy reads joint speeds")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--part", choices=("main", "check", "check_joint_noise"), default="main")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--steps", type=int, help="only with --trial")
    args = parser.parse_args()
    check_repository(args.trial)
    allowed = whole["seeds"] if args.part == "main" else [whole["checks"]["technical_seed"]]
    if args.seed not in allowed:
        parser.error(f"the seeds of {args.part} are {allowed}")
    if args.steps and not args.trial:
        parser.error("--steps needs --trial")
    if args.part == "main":
        noise = 0.0 if args.trial else decided_joint_noise()
    else:
        noise = whole["checks"]["fallback_joint_noise_rad"] if args.part == "check_joint_noise" else 0.0

    config = policy_config(args.sight, args.speeds, args.seed, noise)
    if args.steps:
        config["training"].update(steps=args.steps, save_every=args.steps, validate_every=args.steps, log_every=10)
    name = run_name(args.sight, args.speeds, args.seed, noise)
    folder = results(args.part, name, trial=args.trial)
    state = TrainingState(folder)
    if not state.settle():
        print(f"{name} is finished already")
        return 0
    torch.set_num_threads(args.threads)
    with quiet(results("logs", trial=args.trial) / f"train_{args.part}_{name}.txt"):
        # Before the training begins: missing or wrong data is no failure of a training.
        files = [DATA / f"{split}.h5" for split in ("train", "validation")]
        estimates = [results("estimates", trial=args.trial) / f"{split}.npz" for split in ("train", "validation")]
        training, validation = (make_samples(f, config, e) for f, e in zip(files, estimates))
        used = files if config["exact_poses"] else [*files, *estimates]
        with state.running():
            trainer = make_trainer(folder, config, training, validation)
            write_provenance(folder, used, threads=args.threads, numpy=np.__version__, torch=torch.__version__)
            trainer.run()
    print(f"{name} is trained")
    return 0


if __name__ == "__main__":
    sys.exit(main())
