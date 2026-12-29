"""Train the network that finds objects in the images of one camera. Runs on the CPU.

Recorded object poses are the answers it learns from; they are never an input. Run from any folder:
python scripts/train_finder.py --camera wrist_cam|overhead_cam [--threads 7]
"""

import argparse
import sys
import time

import torch

from check_tasks import load_config
from record_dataset import REPOSITORY
from rivet.policy.finder_training import FinderSamples, train_finder
from train_policy import RUNS


def main():
    parser = argparse.ArgumentParser(description="Train an object finder")
    parser.add_argument("--camera", required=True, choices=("wrist_cam", "overhead_cam"))
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--steps", type=int, help="default from the config")
    parser.add_argument("--name", help="run folder in outputs/runs/")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config, observation = load_config("finder"), load_config("observation")
    if args.steps:
        config["training"]["steps"] = args.steps
    data = REPOSITORY / load_config("dataset")["folder"]
    started = time.monotonic()
    training, validation = (
        FinderSamples(data / f"{split}.h5", args.camera, config, observation) for split in ("train", "validation")
    )
    train_finder(RUNS / (args.name or f"finder_{args.camera}"), config, training, validation)
    print(f"finished in {(time.monotonic() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
