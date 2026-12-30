"""Let the trained object finders watch the recorded moves, and keep what they find.

The policy learns from these estimates, not from the exact poses in the dataset. The images also decide
which object is moved next; moves where that is not the recorded object are marked. Writes
`outputs/dataset/<split>_objects.npz`. Run from any folder, after scripts/train_finder.py:
python scripts/find_objects.py --config policy_fetch [--splits train validation] [--jobs 5]
"""

import os

# Every process needs its own copy of these libraries.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from check_tasks import load_config
from record_dataset import REPOSITORY, RUNS
from rivet.data import DemonstrationDataset
from rivet.policy.finder_training import build_finder
from rivet.policy.moves import track_moves

ENTRIES = ("estimates", "slot", "follows_recording")


def fingerprint(finders):
    """Short text that changes with the weights of the finders and with how their answers are used."""
    finder, tasks = load_config("finder"), load_config("tasks")
    used = [finder["tracker"], finder["moves"], finder["symmetry"], tasks["places"], tasks["objects"]]
    digest = hashlib.sha256(repr(used).encode())
    for camera in sorted(finders):
        for name, values in sorted(finders[camera]["model"].items()):
            digest.update(name.encode() + values.numpy().tobytes())
    return digest.hexdigest()[:16]


def path_of(split):
    return REPOSITORY / load_config("dataset")["folder"] / f"{split}_objects.npz"


def load_estimates(split, finders):
    """What the images say about every move of a split, by episode name. Fails if other finders made it."""
    with np.load(path_of(split)) as file:
        if str(file["fingerprint"]) != fingerprint(finders):
            raise SystemExit(f"{path_of(split)} was made by other finders; run scripts/find_objects.py again")
        names = [name.removesuffix("/slot") for name in file.files if name.endswith("/slot")]
        return {name: {entry: file[f"{name}/{entry}"] for entry in ENTRIES} for name in names}


def watch(job):
    config, split, seeds = job
    torch.set_num_threads(2)
    states = {c: torch.load(RUNS / run / "finder.pt", weights_only=True) for c, run in config["finders"].items()}
    finders = {camera: build_finder(state) for camera, state in states.items()}
    file = REPOSITORY / load_config("dataset")["folder"] / f"{split}.h5"
    data = DemonstrationDataset(file, 1, exact_poses=True, tasks=config["tasks"])
    settings = [load_config(name) for name in ("finder", "observation", "tasks")]
    return track_moves(data, finders, *settings, seeds=seeds)


def main():
    parser = argparse.ArgumentParser(description="Find the objects of all recorded moves")
    parser.add_argument("--config", required=True, help="policy config in configs/, without .yaml")
    parser.add_argument("--splits", nargs="+", default=("train", "validation"))
    parser.add_argument("--jobs", type=int, default=5, help="processes; each needs about 1 GB of memory")
    args = parser.parse_args()
    config, started = load_config(args.config), time.monotonic()
    states = {c: torch.load(RUNS / run / "finder.pt", weights_only=True) for c, run in config["finders"].items()}
    for split in args.splits:
        file = REPOSITORY / load_config("dataset")["folder"] / f"{split}.h5"
        infos = DemonstrationDataset(file, 1, tasks=config["tasks"], cameras=()).infos
        seeds = sorted({info["seed"] for info in infos})
        moves = {}
        with ProcessPoolExecutor(args.jobs) as pool:
            for part in pool.map(watch, [(config, split, set(seeds[i :: 20])) for i in range(20)]):
                moves |= part
        rows = {f"{name}/{entry}": getattr(move, entry) for name, move in moves.items() for entry in ENTRIES}
        np.savez_compressed(path_of(split), fingerprint=fingerprint(states), **rows)
        other = sum(not move.follows_recording for move in moves.values())
        seconds = time.monotonic() - started
        print(f"{split}: {len(moves)} moves, {other} with another object, {seconds:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
