"""Evaluate the image policies of stage B on the CPU: 100 scenes each, and the offline measures. Plan: Section 5.

python scripts/research/evaluate_stage_b.py --version a|b|c [--jobs 6] [--trial]
python scripts/research/evaluate_stage_b.py --summary
The first writes `scenes/scenes.csv` and `offline/offline.json` to the folder of the version. If it was
interrupted, it does the missing part again. The second reads all three versions and applies the rule for the
main study.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np
import torch
from evaluate_study import last_checkpoint
from image_policy import ImageSamples, load_image_model, make_image_policy, stage_b
from offline_measures import moments
from study import check_repository, load_config, results_folder, study, unused_seeds, write_provenance

from rivet.data import DemonstrationDataset
from rivet.envs import CONFIG_NAMES, BenchEnv
from rivet.policy.evaluation import measure_jerk, run_scene
from rivet.policy.samples import CommandEncoder
from rivet.tasks import load_layout

COLUMNS = ("seed", "kind", "success", "cause", "details", "steps", "lifted", "unreachable", "speed_ratio")

_ready = None


@contextmanager
def whole_folder(target):
    """A folder that gets its name only once it is complete, so that an interrupted run does not count."""
    part = target.with_name(f"{target.name}_unfinished")
    part.mkdir(exist_ok=True)
    yield part
    part.rename(target)


def run_one(job):
    """One scene: its row."""
    global _ready
    path, seed = job
    if _ready is None:
        torch.set_num_threads(1)
        model, config, _ = load_image_model(path)
        configs = {name: load_config(name) for name in CONFIG_NAMES}
        encoder = CommandEncoder(load_layout(configs["tasks"]))
        _ready = BenchEnv(configs), make_image_policy(model, config, encoder)
    env, policy = _ready
    speeds = []
    env.on_step = lambda: speeds.append(env.robot.arm_speeds_rad_s)
    result = run_scene(env, policy, seed, "fetch")["row"]
    env.on_step = None
    row = {key: result[key] for key in COLUMNS}
    row["jerk_rms"], row["jerk_99"] = measure_jerk(np.stack(speeds), env.robot.model.opt.timestep)
    return row


def evaluate(path, folder, seeds, jobs):
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(run_one, [(path, seed) for seed in seeds]))
    with (folder / "scenes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def other_scenes(kinds, places_m, min_distance_m):
    """For every move, the next one with the same kind of named object that lies far enough away, or -1.

    With another kind, the other images might not show the named object at all.
    """
    count = len(kinds)
    found = np.full(count, -1)
    for i in range(count):
        for k in ((i + j) % count for j in range(1, count)):
            if kinds[k] == kinds[i] and np.linalg.norm(places_m[k] - places_m[i]) >= min_distance_m:
                found[i] = k
                break
    return found


def measure(model, batch, kinds, places_m, cameras, offline):
    """The offline measures of stage A, with the images of another scene in place of the swapped place."""
    ahead = offline["ahead"]
    own = model.predict(batch)[:, ahead, :3].numpy()
    error_mm = 1000 * np.linalg.norm(own - batch["actions"][:, ahead, :3].numpy(), axis=-1)
    result = {"moves": len(own), "target_error_mm": float(torch.as_tensor(error_mm).median())}
    partner = other_scenes(kinds, places_m, offline["min_swap_m"])
    used = partner >= 0
    result["swapped_moves"] = int(used.sum())
    if used.any():
        changed = {camera: batch[camera][partner] for camera in cameras}
        swapped = model.predict({**batch, **changed})[:, ahead, :3].numpy()
        moved = places_m[partner] - places_m
        followed = ((swapped - own)[:, :2] * moved)[used].sum() / (moved[used] ** 2).sum()
        result["swap_followed"] = float(followed)
    return result


def named_places(path, samples, step):
    """Kind of the named object of every move, and where it is along the bench at a step."""
    exact = DemonstrationDataset(path, 1, exact_poses=True, tasks=["fetch"], cameras=())
    if exact.names != samples._data.names:
        raise ValueError(f"{path} should hold fetch moves only")
    firsts = np.cumsum([0, *(exact.length(i) for i in range(len(exact.infos) - 1))])
    rows = [list(info["objects"]).index(info["object"]) for info in exact.infos]
    poses = [exact.numbers(int(first) + step)["object_poses"][row] for first, row in zip(firsts, rows)]
    return [info["kind"] for info in exact.infos], np.array(poses)[:, :2]


def measure_offline(path, recordings):
    """The measures at all steps that stage A uses, on the same recorded moves."""
    model, config, _ = load_image_model(path)
    samples = ImageSamples(recordings, {k: v for k, v in config.items() if k != "places"}, _encoder())
    offline = study()["offline"]
    results = {}
    for step in offline["steps"]:
        kinds, places_m = named_places(recordings, samples, step)
        batch = moments(samples, step)
        results[f"step_{step}"] = measure(model, batch, kinds, places_m, config["cameras"], offline)
    return results


def _encoder():
    return CommandEncoder(load_layout(load_config("tasks")))


def judge(solved, scenes, enough):
    """The rule for the main study. `solved` holds the solved scenes of every version. Versions are not ranked."""
    passed = {version: count >= enough * scenes for version, count in solved.items()}
    return {"scenes": scenes, "solved": solved, "passed": passed, "main_study_possible": any(passed.values())}


def summarise(root):
    settings = stage_b()
    seeds = list(unused_seeds(settings["scenes"]))
    solved = {}
    for version in settings["versions"]:
        with (root / version / "scenes" / "scenes.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if [int(row["seed"]) for row in rows] != seeds:
            raise ValueError(f"version {version} was not evaluated on the scenes of the plan")
        solved[version] = sum(row["success"] == "True" for row in rows)
    return judge(solved, len(seeds), settings["enough_solved"])


def main():
    settings = stage_b()
    parser = argparse.ArgumentParser(description="Evaluate the image policies of stage B")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--version", choices=settings["versions"])
    which.add_argument("--summary", action="store_true", help="apply the rule to all three versions")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--trial", action="store_true", help="a policy of a trial, on scenes that count for nothing")
    args = parser.parse_args()
    check_repository(args.trial)
    if args.summary:
        result = summarise(results_folder("b", trial=args.trial))
        target = results_folder("b", trial=args.trial) / "summary.json"
        if target.exists():
            raise SystemExit(f"{target} exists already; results are never overwritten")
        target.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0

    run = results_folder("b", args.version, trial=args.trial)
    path = last_checkpoint(run)
    if not args.trial and int(path.stem.removeprefix("step_")) != settings["policy"]["training"]["steps"]:
        raise SystemExit(f"the training of version {args.version} is not finished")
    recordings = results_folder("recordings", trial=args.trial) / "moves.h5"
    scenes, offline = run / "scenes", run / "offline"
    if scenes.exists() and offline.exists():
        raise SystemExit(f"{run} has been evaluated already; results are never overwritten")
    started = time.monotonic()
    if not offline.exists():
        with whole_folder(offline) as folder:
            results = measure_offline(path, recordings)
            (folder / "offline.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            write_provenance(folder, [path, recordings], stage_b=settings)
        print(json.dumps(results, indent=2), flush=True)
    if not scenes.exists():
        entry = study()["scene_sets"]["trial"] if args.trial else settings["scenes"]
        with whole_folder(scenes) as folder:
            rows = evaluate(path, folder, unused_seeds(entry), args.jobs)
            write_provenance(folder, [path], stage_b=settings)
        print(f"version {args.version}: {sum(row['success'] for row in rows)}/{len(rows)} solved")
    print(f"finished in {time.monotonic() - started:.0f} s; saved to {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
