"""Let the trained object finders watch the recorded moves, and keep what they find.

The policy learns from these estimates, not from the exact poses in the dataset. Writes
`outputs/dataset/<split>_objects.npz`. Run from any folder, after scripts/train_finder.py:
python scripts/find_objects.py --config policy_fetch [--splits train validation] [--threads 10]
"""

import argparse
import hashlib
import sys
import time

import numpy as np
import torch

from check_tasks import load_config
from record_dataset import REPOSITORY, RUNS
from rivet.data import DemonstrationDataset
from rivet.policy.finder_training import build_finder
from rivet.policy.tracker import track_moves


def fingerprint(finders):
    """Short text that changes with the weights of the finders and with how their answers are combined."""
    digest = hashlib.sha256(repr(sorted(load_config("finder")["tracker"].items())).encode())
    for camera in sorted(finders):
        for name, values in sorted(finders[camera]["model"].items()):
            digest.update(name.encode() + values.numpy().tobytes())
    return digest.hexdigest()[:16]


def path_of(split):
    return REPOSITORY / load_config("dataset")["folder"] / f"{split}_objects.npz"


def load_estimates(split, finders):
    """The estimates of a split by episode name. Fails if other finders made them."""
    with np.load(path_of(split)) as file:
        if str(file["fingerprint"]) != fingerprint(finders):
            raise SystemExit(f"{path_of(split)} was made by other finders; run scripts/find_objects.py again")
        return {name: file[name] for name in file.files if name != "fingerprint"}


def main():
    parser = argparse.ArgumentParser(description="Find the objects of all recorded moves")
    parser.add_argument("--config", required=True, help="policy config in configs/, without .yaml")
    parser.add_argument("--splits", nargs="+", default=("train", "validation"))
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config, started = load_config(args.config), time.monotonic()
    states = {c: torch.load(RUNS / run / "finder.pt", weights_only=True) for c, run in config["finders"].items()}
    finders = {camera: build_finder(state) for camera, state in states.items()}
    for split in args.splits:
        file = REPOSITORY / load_config("dataset")["folder"] / f"{split}.h5"
        data = DemonstrationDataset(file, 1, tasks=config["tasks"])
        estimates = track_moves(data, finders, load_config("finder"), load_config("observation"))
        np.savez_compressed(path_of(split), fingerprint=fingerprint(states), **estimates)
        print(f"{split}: {len(estimates)} moves, {time.monotonic() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
