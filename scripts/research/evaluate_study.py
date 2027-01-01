"""Let a policy solve the scenes of the study with an ordinary, a corrected and an uncorrected reading.

Writes one folder per policy and set of scenes: `scenes.csv` with one row per run and scene, and `course.npz`
with the first steps of every run. Run from any folder:
python scripts/research/evaluate_study.py --part a|check_2 --name NAME --scenes stage_a|check_2 [--jobs 6]
python scripts/research/evaluate_study.py --released small_noconf_speed --scenes check_1
`--trial --scenes trial` tries this script out on scenes that count for nothing.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sight import WrongSight
from study import REPOSITORY, check_repository, load_config, results_folder, study, unused_seeds, write_provenance

from rivet.envs import CONFIG_NAMES, BenchEnv
from rivet.policy.evaluation import measure_jerk, run_scene
from rivet.policy.execution import Policy, load_eyes, load_model
from rivet.policy.samples import CommandEncoder
from rivet.tasks import load_layout

RELEASED = ("small_noconf_speed", "small_noconf_nospeed")

_ready = None


def prepare(path):
    """Environment and policy of a checkpoint, and the error it was trained with."""
    torch.set_num_threads(1)
    model, config, _ = load_model(path)
    configs = {name: load_config(name) for name in CONFIG_NAMES}
    eyes = None
    if config["exact_poses"]:
        configs["observation"] = {"cameras": {}}
    else:
        eyes = load_eyes(path, load_config("finder"), configs["observation"], configs["tasks"])
    env = BenchEnv(configs)
    policy = Policy(model, config, CommandEncoder(load_layout(configs["tasks"])), eyes=eyes)

    def true_position():
        command = env.scene.command
        name = next(name for name, kind in env.scene.kinds.items() if kind == command.kind)
        return env.robot.object_pose(name)[0]

    sight = WrongSight(policy, study(), configs["tasks"]["scenes"], true_position)
    return env, sight, config.get("sight", {"error_m": 0.0})["error_m"]


def run_start(env, sight, seed, last_step):
    """Only the first steps of a scene, as `run_scene` would do them."""
    observation, _ = env.reset(seed=seed, options={"task": "fetch", "mode": "some"})
    command = env.scene.command
    sight.start(command.task, command.kind, command.place)
    for step in range(last_step + 1):
        pose = None
        if sight.uses_exact_poses:
            name = next(name for name, kind in env.scene.kinds.items() if kind == command.kind)
            pose = env.robot.data.joint(f"{name}_free").qpos.copy()
        action = sight.act(observation, pose)
        if step < last_step:
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    return {"kind": command.kind}


def run_one(job):
    """One run of one scene: its row, and the course of the first steps."""
    global _ready
    path, seed, run, full, last_step = job
    if _ready is None:
        _ready = prepare(path)
    env, sight, error_m = _ready
    sight.prepare(seed, run, error_m)
    row = {"run": run, "seed": seed, "full": full}
    if full:
        speeds = []
        env.on_step = lambda: speeds.append(env.robot.arm_speeds_rad_s)
        result = run_scene(env, sight, seed, "fetch")["row"]
        env.on_step = None
        keys = ("kind", "success", "cause", "details", "steps", "lifted", "unreachable", "speed_ratio")
        row |= {key: result[key] for key in keys}
        row["jerk_rms"], row["jerk_99"] = measure_jerk(np.stack(speeds), env.robot.model.opt.timestep)
    else:
        row |= run_start(env, sight, seed, last_step)
    course = {key: np.array(values) for key, values in sight.course.items()}
    row["recorded_steps"] = len(course["hand_m"])
    # A scene that ended early keeps its last values.
    missing = last_step + 1 - row["recorded_steps"]
    course = {key: np.concatenate([v, np.repeat(v[-1:], missing, 0)]) for key, v in course.items()}
    return row, {**course, "direction": sight.direction}


def evaluate(path, folder, entry, jobs):
    """Run all scenes of a set. `entry` is one of `scene_sets`."""
    seeds = unused_seeds(entry)
    last_step = study()["correction"]["last_step"]
    work = [(path, s, run, length == "full", last_step) for run, length in entry["runs"].items() for s in seeds]
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(run_one, work, chunksize=4))
    columns = list(dict.fromkeys(key for row, _ in results for key in row))
    with (folder / "scenes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(row for row, _ in results)
    arrays = {"seeds": np.array(seeds)}
    for number, run in enumerate(entry["runs"]):
        part = [course for _, course in results[number * len(seeds) : (number + 1) * len(seeds)]]
        arrays |= {f"{run}/{key}": np.stack([course[key] for course in part]) for key in part[0]}
    np.savez_compressed(folder / "course.npz", **arrays)
    return [row for row, _ in results]


def last_checkpoint(folder: Path) -> Path:
    return max((folder / "checkpoints").glob("step_*.pt"))


def main():
    sets = study()["scene_sets"]
    parser = argparse.ArgumentParser(description="Evaluate a policy of the study")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--name", help="folder of a policy of the study")
    which.add_argument("--released", choices=RELEASED, help="a run of M5, only for check 1")
    parser.add_argument("--part", choices=("a", "check_2"), default="a")
    parser.add_argument("--scenes", choices=sets, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    check_repository(args.trial)
    wanted = "check_1" if args.released else {"a": "stage_a", "check_2": "check_2"}[args.part]
    if args.trial:
        wanted = "trial"  # trials must not look at the scenes of a check or a result
    if args.scenes != wanted:
        parser.error(f"this policy belongs to the scenes of {wanted}")
    if args.released:
        path = last_checkpoint(REPOSITORY / "outputs" / "runs" / args.released)
        folder = results_folder("check_1", args.released, trial=args.trial)
    else:
        run = results_folder(args.part, args.name, trial=args.trial)
        path, folder = last_checkpoint(run), run / args.scenes
    if folder.exists():
        raise SystemExit(f"{folder} exists already; results are never overwritten")
    folder.mkdir(parents=True)

    started = time.monotonic()
    rows = evaluate(path, folder, sets[args.scenes], args.jobs)
    write_provenance(folder, [path], scenes=args.scenes)
    for run in sets[args.scenes]["runs"]:
        part = [row for row in rows if row["run"] == run]
        solved = f"{sum(r['success'] for r in part)}/{len(part)} solved" if part[0]["full"] else f"{len(part)} short"
        print(f"{run:<8}{solved}")
    print(f"finished in {time.monotonic() - started:.0f} s; saved to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
