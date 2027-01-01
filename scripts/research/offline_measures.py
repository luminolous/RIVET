"""Measure a policy of stage A on recorded moves, without running the robot. Plan: Section 2.5.

Writes `offline.json` to the folder of the policy. Run from any folder, after record_moves.py:
python scripts/research/offline_measures.py --part a|check_2 --name NAME [--trial]
"""

import argparse
import json
import sys

import numpy as np
import torch
from evaluate_study import last_checkpoint
from sight import scene_direction, shift_far
from study import check_repository, load_config, results_folder, study, write_provenance
from train_study import make_samples

from rivet.envs import STATE_SIZES
from rivet.policy.execution import load_model


def moments(samples, step):
    """The same step of every move, as one batch."""
    lengths = [samples._data.length(episode) for episode in range(len(samples.infos))]
    firsts = np.cumsum([0, *lengths[:-1]])
    return torch.utils.data.default_collate([samples[int(first) + step] for first in firsts])


def partners(places_m, min_distance_m):
    """For every move, the next one in the list whose object lies far enough away."""
    count = len(places_m)
    found = []
    for i in range(count):
        others = [(i + j) % count for j in range(1, count)]
        far = [k for k in others if (places_m[k] - places_m[i]).norm() >= min_distance_m]
        if not far:
            raise ValueError(f"no other object lies {min_distance_m} m away from that of move {i}")
        found.append(far[0])
    return torch.tensor(found)


def measure(model, batch, directions, error_m, settings):
    """All offline measures at one step. `directions` holds the error direction of each scene."""
    offline, near_m = settings["offline"], settings["sight"]["near_m"]
    ahead = offline["ahead"]
    offset = error_m * directions

    def read(pose):
        return {**batch, "object_pose": shift_far(pose, batch["hand_position"], offset, near_m)}

    def target(values):
        return model.predict(values)[:, ahead, :3]

    def error_mm(prediction):
        return float((prediction - batch["actions"][:, ahead, :3]).norm(dim=-1).median()) * 1000

    usual = read(batch["object_pose"])
    own = target(usual)
    partner = partners(batch["object_pose"][:, :2], offline["min_swap_m"])
    swapped = read(batch["object_pose"][partner])
    moved = (swapped["object_pose"] - usual["object_pose"])[:, :2]
    followed = float(((target(swapped) - own)[:, :2] * moved).sum() / (moved**2).sum())
    result = {"moves": len(own), "target_error_mm": error_mm(own), "swap_followed": followed}
    if model_reads_speeds(model):
        begins = dict(zip(STATE_SIZES, np.cumsum([0, *STATE_SIZES.values()])))
        names = ("arm_speeds_rad_s", "hand_speeds_rad_s")
        columns = [int(begins[name]) + i for name in names for i in range(STATE_SIZES[name])]
        for label, speeds in (("zero", torch.zeros(len(own), len(columns))), ("other", batch["state"][partner][:, columns])):
            state = batch["state"].clone()
            state[:, columns] = speeds
            result[f"target_error_{label}_speeds_mm"] = error_mm(target({**usual, "state": state}))
    return result


def model_reads_speeds(model):
    return len(model._columns) == sum(STATE_SIZES.values())


def main():
    parser = argparse.ArgumentParser(description="Offline measures of a policy of stage A")
    parser.add_argument("--part", choices=("a", "check_2"), default="a")
    parser.add_argument("--name", required=True)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    check_repository(args.trial)
    settings = study()
    folder = results_folder(args.part, args.name, trial=args.trial)
    target = folder / "offline"
    if target.exists():
        raise SystemExit(f"{target} exists already; results are never overwritten")
    path = last_checkpoint(folder)
    model, config, _ = load_model(path)
    recordings = results_folder("recordings", trial=args.trial) / "moves.h5"
    samples, _ = make_samples(recordings, config)
    scenes = load_config("tasks")["scenes"]
    results = {}
    for step in settings["offline"]["steps"]:
        batch = moments(samples, step)
        size = settings["correction"]["size_m"]
        directions = [
            scene_direction(info["seed"], pose[:3].numpy().astype(float), size, scenes)
            for info, pose in zip(samples.infos, batch["object_pose"])
        ]
        directions = torch.as_tensor(np.array(directions), dtype=torch.float32)
        results[f"step_{step}"] = measure(model, batch, directions, config["sight"]["error_m"], settings)
    target.mkdir()
    (target / "offline.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_provenance(target, [path, recordings])
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
