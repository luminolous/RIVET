"""Let a trained policy solve scenes it has never seen, and report every failure with its cause.

Results go to the run folder: `evaluations/<split>_<step>.csv` with one row per scene, and the course of
some successes and failures as `.npz` files. With --first-seed, the seed is part of the file names.
Run from any folder:
python scripts/evaluate_policy.py --run NAME [--step 15000] [--split validation] [--count 50] [--jobs 5]
    [--first-seed 2050700] [--predict-every 8] [--older-weight 0]
Without --step, the last checkpoint is used. Use `--split test` only for the final test.
"""

import os

# Every process needs its own copy of these libraries. One thread each keeps the memory use low.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from check_tasks import load_config
from rivet.envs import CONFIG_NAMES, BenchEnv
from rivet.policy.evaluation import evaluation_seeds, run_scene
from rivet.policy.execution import Policy, load_eyes, load_model
from rivet.policy.samples import CommandEncoder
from rivet.tasks import load_layout
from train_policy import RUNS

COURSES = 3  # successes and failures whose course is kept, per task

_ready = None


def prepare(path, execution, env_type=BenchEnv):
    """The environment and the policy of a checkpoint."""
    torch.set_num_threads(1)
    model, config, _ = load_model(path)
    config = {**config, "execution": execution}
    configs = {name: load_config(name) for name in CONFIG_NAMES}
    if config["exact_poses"]:
        configs["observation"] = {"cameras": {}}
    encoder = CommandEncoder(load_layout(configs["tasks"]))
    eyes = load_eyes(path, load_config("finder"), configs["observation"], configs["tasks"])
    return env_type(configs), Policy(model, config, encoder, eyes=eyes)


def run(job):
    global _ready
    path, seed, task, execution = job
    if _ready is None:
        _ready = prepare(path, execution)
    return run_scene(*_ready, seed, task)


def share(rows):
    return f"{sum(r['success'] for r in rows)}/{len(rows)}"


def main():
    parser = argparse.ArgumentParser(description="Evaluate a policy")
    parser.add_argument("--run", required=True, help="folder in outputs/runs/")
    parser.add_argument("--config", help="file name in configs/, if the run has another name")
    parser.add_argument("--step", type=int, help="training step of the checkpoint; default: the last one")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--count", type=int, help="scenes per task; default from the config")
    parser.add_argument("--first-seed", type=int, help="other validation scenes than the usual ones")
    parser.add_argument("--jobs", type=int, default=5, help="processes; each needs about 1 GB of memory")
    parser.add_argument("--predict-every", type=int, help="actions per prediction; default from the config")
    parser.add_argument("--older-weight", type=float, help="weight of older predictions; default from the config")
    args = parser.parse_args()
    checkpoints = RUNS / args.run / "checkpoints"
    path = checkpoints / f"step_{args.step:06d}.pt" if args.step else max(checkpoints.glob("step_*.pt"))
    _, config, step = load_model(path)
    # How the policy is run may have changed since the training, so it comes from the config file.
    config = {**config, **{key: load_config(args.config or args.run)[key] for key in ("execution", "evaluation")}}
    count = args.count or config["evaluation"]["scenes"]
    seeds = evaluation_seeds(load_config("dataset"), config, args.split, count, args.first_seed)

    started = time.monotonic()
    changes = {"predict_every": args.predict_every, "older_weight": args.older_weight}
    execution = config["execution"] | {key: value for key, value in changes.items() if value is not None}
    tasks = config["evaluation"].get("tasks", config["tasks"])
    jobs = [(path, seed, task, execution) for task in tasks for seed in seeds]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, jobs))
    rows = [result["row"] for result in results]

    folder = RUNS / args.run / "evaluations"
    folder.mkdir(exist_ok=True)
    name = f"{args.split}_{step:06d}" + (f"_from_{args.first_seed}" if args.first_seed else "")
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    kept = Counter()
    for result in results:
        row = result["row"]
        key = row["task"], row["success"]
        if kept[key] < COURSES:
            kept[key] += 1
            word = "success" if row["success"] else "failure"
            np.savez_compressed(folder / f"{name}_{row['task']}_{word}_{row['seed']}.npz", **result["course"])

    print(f"{args.run}, step {step}, {args.split} scenes from seed {seeds[0]}, {execution}\n")
    for key in ("task", "kind"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        for value, group in sorted((v, g) for v, g in groups.items() if v):
            print(f"{value:<16}{share(group):>7}")
        print()
    for row in rows:
        if not row["success"]:
            objects = f"{row['kind']} {row['placed']}/{row['named']}".strip()
            print(f"    {row['task']} {row['seed']}, {objects}: {row['cause']} ({row['details']})")
    print(f"\nsuccess    {share(rows)}")
    print(f"causes     {', '.join(f'{n} x {c}' for c, n in Counter(r['cause'] for r in rows if r['cause']).items())}")
    rate = load_config("environment")["policy_rate_hz"]
    good = [row["steps"] / rate for row in rows if row["success"]]
    print(f"time       {np.mean(good):.1f} s per solved scene" if good else "time       no solved scene")
    print(f"finished in {time.monotonic() - started:.0f} s; saved to {folder / name}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
