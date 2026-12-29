"""Train a policy on the recorded demonstrations.

The run folder keeps config, logs and checkpoints. The same command continues a stopped run.
Run from any folder:
python scripts/train_policy.py --config policy_fetch_exact [--name NAME] [--device cuda|cpu] [--workers 0]
"""

import argparse
import sys
import time

import torch

from check_tasks import load_config
from record_dataset import REPOSITORY, RUNS
from find_objects import load_estimates
from rivet.policy.samples import CommandEncoder, PolicySamples
from rivet.policy.training import Trainer
from rivet.tasks import load_layout


def main():
    parser = argparse.ArgumentParser(description="Train a policy")
    parser.add_argument("--config", required=True, help="file name in configs/, without .yaml")
    parser.add_argument("--name", help="run folder in outputs/runs/; default: the name of the config")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0, help="processes that read samples")
    args = parser.parse_args()
    config = load_config(args.config)
    folder = RUNS / (args.name or args.config)
    data = REPOSITORY / load_config("dataset")["folder"]
    encoder = CommandEncoder(load_layout(load_config("tasks")))

    started = time.monotonic()
    finders, extra = None, {"train": {}, "validation": {}}
    if not config["exact_poses"]:
        finders = {c: torch.load(RUNS / run / "finder.pt", weights_only=True) for c, run in config["finders"].items()}
        symmetry = load_config("finder")["symmetry"]
        extra = {split: {"estimates": load_estimates(split, finders), "symmetry": symmetry} for split in extra}
    training = PolicySamples(data / "train.h5", config, encoder, **extra["train"])
    validation = PolicySamples(data / "validation.h5", config, encoder, **extra["validation"])
    trainer = Trainer(folder, config, training, validation, encoder.size, args.device, args.workers, finders)
    count = sum(p.numel() for p in trainer.model.parameters())
    print(f"{len(training)} training and {len(validation)} validation samples, {count / 1e6:.1f} M parameters")
    print(f"{folder} on {args.device}, from step {trainer.step}", flush=True)
    trainer.run()
    print(f"finished in {(time.monotonic() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
