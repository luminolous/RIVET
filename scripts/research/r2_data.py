"""Make what the trainings of R2 need: new recordings, and what the finders see in all recorded moves.

Run from any folder: python scripts/research/r2_data.py [--jobs 5] [--trial]
Writes `recordings/moves.h5` and `estimates/` to `outputs/research/r2/`. The older estimates in
`outputs/dataset/` are neither read nor changed.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from r2_study import results, settings, unused_seeds, whole_folder, write_provenance
from record_moves import collect, recording_configs
from study import DATA, check_repository, load_config

# isort: split
# Found only after `study` has added the folder of the released scripts.
from find_objects import ENTRIES, RUNS, fingerprint

from rivet.data import DemonstrationDataset, EpisodeWriter
from rivet.policy.finder_training import build_finder
from rivet.policy.moves import track_moves

PARTS = 20


def finder_states():
    """The content of the two `finder.pt` files, by camera."""
    runs = settings()["sights"]["finders"]["finders"]
    return {camera: torch.load(RUNS / run / "finder.pt", weights_only=True) for camera, run in runs.items()}


def watch(job):
    path, seeds = job
    torch.set_num_threads(2)
    finders = {camera: build_finder(state) for camera, state in finder_states().items()}
    data = DemonstrationDataset(path, 1, exact_poses=True, tasks=settings()["policy"]["tasks"])
    return track_moves(data, finders, *(load_config(n) for n in ("finder", "observation", "tasks")), seeds=seeds)


def find_estimates(path, target, jobs):
    """What the finders see in the fetch moves of a file. Returns how far off the places are."""
    data = DemonstrationDataset(path, 1, exact_poses=True, tasks=settings()["policy"]["tasks"], cameras=())
    seeds = sorted({info["seed"] for info in data.infos})
    moves = {}
    with ProcessPoolExecutor(jobs) as pool:
        for part in pool.map(watch, [(path, set(seeds[i::PARTS])) for i in range(PARTS)]):
            moves |= part
    rows = {f"{name}/{entry}": getattr(move, entry) for name, move in moves.items() for entry in ENTRIES}
    np.savez_compressed(target, fingerprint=fingerprint(finder_states()), **rows)
    return estimate_errors(data, moves)


def estimate_errors(data, moves):
    """Distance along the bench between estimate and object at the start of the moves, in millimetres."""
    errors = []
    for episode, name in enumerate(data.names):
        row = list(data.infos[episode]["objects"]).index(data.infos[episode]["object"])
        exact = data._poses[episode][0, row, :2]
        errors.append(1000 * float(np.linalg.norm(moves[name].estimates[0, :2] - exact)))
    return {
        "moves": len(errors),
        "left_out": sum(not move.follows_recording for move in moves.values()),
        "median_mm": float(np.median(errors)),
        "quantile_90_mm": float(np.quantile(errors, 0.9)),
        "largest_mm": max(errors),
        "over_20_mm": sum(error > 20 for error in errors),
    }


def load_moves(path):
    """Estimates by episode name, for `PolicySamples`. Fails if other finders made them."""
    with np.load(path) as file:
        if str(file["fingerprint"]) != fingerprint(finder_states()):
            raise SystemExit(f"{path} was made by other finders")
        names = [name.removesuffix("/slot") for name in file.files if name.endswith("/slot")]
        return {name: {entry: file[f"{name}/{entry}"] for entry in ENTRIES} for name in names}


def main():
    parser = argparse.ArgumentParser(description="Recordings and estimates for study R2")
    parser.add_argument("--jobs", type=int, default=5, help="processes; each needs about 1 GB of memory")
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    check_repository(args.trial)
    started = time.monotonic()
    recordings = results("recordings", trial=args.trial)
    if not recordings.exists():
        entry = settings()["scene_sets"]["trial"] if args.trial else settings()["recordings"]
        with whole_folder(recordings) as folder:
            (folder / "moves.h5").unlink(missing_ok=True)  # the rest of an interrupted start of this script
            problems = []
            jobs = [(seed, entry) for seed in unused_seeds(entry)]
            with (
                EpisodeWriter(folder / "moves.h5", recording_configs(entry)) as writer,
                ProcessPoolExecutor(2 * args.jobs) as pool,
            ):
                for seed, summary, episodes in pool.map(collect, jobs):
                    writer.add(seed, summary, episodes)
                    problems += [f"{seed}: {summary['problem']}"] * bool(summary["problem"])
            write_provenance(folder, [folder / "moves.h5"], discarded=problems)
        print(f"{entry['count'] - len(problems)} of {entry['count']} moves kept", flush=True)
    files = {"train": DATA / "train.h5", "validation": DATA / "validation.h5", "recordings": recordings / "moves.h5"}
    estimates = results("estimates", trial=args.trial)
    if not estimates.exists():
        with whole_folder(estimates) as folder:
            errors = {name: find_estimates(path, folder / f"{name}.npz", args.jobs) for name, path in files.items()}
            (folder / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
            runs = settings()["sights"]["finders"]["finders"]
            write_provenance(folder, [*files.values(), *(RUNS / run / "finder.pt" for run in runs.values())])
        print(json.dumps(errors, indent=2))
    print(f"finished in {time.monotonic() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
