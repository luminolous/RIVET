"""Check the recorded dataset and measure how fast training samples can be read.

Run from any folder:  python scripts/check_dataset.py [--folder FOLDER] [--actions 16] [--jobs 1 4 8]
`--actions` is the number of actions per sample.
"""

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from check_tasks import load_config
from record_dataset import REPOSITORY
from rivet.data import DATA_CONFIG_NAMES, DemonstrationDataset, read_commands, split_of
from rivet.envs import STATE_SIZES, BenchEnv
from rivet.sim import load_objects

SAMPLES = 2000  # per process, for the speed


def find_problems(split, dataset, commands, config, configs):
    problems = []
    training = {name for name, item in load_objects(configs["objects"]).items() if not item.held_back}
    space = BenchEnv({**configs, "observation": {"cameras": {}}}).action_space
    wrong = sorted(seed for seed in commands if split_of(config, seed) != split)
    if wrong:
        problems.append(f"seeds of another split: {wrong[:5]}")
    present = {info["seed"] for info in dataset.infos}
    expected = {seed for seed, summary in commands.items() if not summary["problem"]}
    if present != expected:
        problems.append("the list of commands does not match the episodes")
    rng = np.random.default_rng(0)
    end = 0
    for number, info in enumerate(dataset.infos):
        begin = end
        while end < len(dataset) and dataset.locate(end)[0] == number:
            end += 1
        if not set(info["objects"]) <= training | {f"{kind}_{i}" for kind in training for i in range(1, 9)}:
            problems.append(f"{dataset.names[number]}: unknown or held-back object")
        for index in (begin, int(rng.integers(begin, end)), end - 1):
            sample = dataset[index]
            actions = sample["actions"]
            if not (np.isfinite(actions).all() and space.contains(actions[0])):
                problems.append(f"{dataset.names[number]}: action outside the action space")
            if not all(np.isfinite(sample[name]).all() for name in STATE_SIZES):
                problems.append(f"{dataset.names[number]}: state is not finite")
            for camera, view in configs["observation"]["cameras"].items():
                width, height = view["image_size"]
                if sample[camera].shape != (height, width, 3) or sample[camera].std() < 5:
                    problems.append(f"{dataset.names[number]}: bad image from {camera}")
    return problems


def read_samples(job):
    dataset, seed = job
    rng = np.random.default_rng(seed)
    dataset[0]  # opens the file
    begin = time.perf_counter()
    for index in rng.integers(len(dataset), size=SAMPLES):
        dataset[int(index)]
    return time.perf_counter() - begin


def measure_speed(dataset, processes):
    """Samples per second in random order, summed over all processes."""
    with ProcessPoolExecutor(processes) as pool:
        times = list(pool.map(read_samples, [(dataset, seed) for seed in range(processes)]))
    return processes * SAMPLES / max(times)


def main():
    parser = argparse.ArgumentParser(description="Dataset check")
    config = load_config("dataset")
    parser.add_argument("--folder", type=Path, default=REPOSITORY / config["folder"])
    parser.add_argument("--actions", type=int, default=16)
    parser.add_argument("--jobs", type=int, nargs="+", default=[1, 4, 8], help="reader processes to try")
    args = parser.parse_args()
    configs = {name: load_config(name) for name in DATA_CONFIG_NAMES}
    kinds = sorted(configs["tasks"]["objects"])
    failed = False
    everything = {}
    for split in config["splits"]:
        path = args.folder / f"{split}.h5"
        if not path.exists():
            print(f"{split}: not recorded\n")
            continue
        dataset, commands = DemonstrationDataset(path, args.actions), read_commands(path)
        everything[split] = {seed for seed in commands}
        problems = find_problems(split, dataset, commands, config, configs)
        discarded = Counter(c["problem"] for c in commands.values() if c["problem"])
        moves = {key: Counter(info[key] for info in dataset.infos) for key in ("task", "kind", "place")}
        if split == "train":
            missing = [k for k in kinds if not moves["kind"][k]]
            missing += [t for t in ("fetch", "sort", "tidy") if not moves["task"][t]]
            for bin_name in configs["tasks"]["bins"]:
                if not any(i["task"] == "sort" and i["place"] == bin_name for i in dataset.infos):
                    missing.append(f"sort into {bin_name}")
            if missing:
                problems.append(f"missing in the training split: {', '.join(missing)}")
        print(f"{split}: {len(commands)} commands, {len(dataset.names)} moves, {len(dataset)} steps", end="")
        print(f", {path.stat().st_size / 1e6:.0f} MB")
        for key, counts in moves.items():
            print(f"    {key:<10}{', '.join(f'{name} {count}' for name, count in counts.most_common())}")
        print(f"    discarded {', '.join(f'{n} x {p}' for p, n in discarded.items()) or 'none'}")
        for problem in problems:
            print(f"    PROBLEM   {problem}")
        print(flush=True)
        failed |= bool(problems)
        if split == "train":
            for processes in args.jobs:
                speed = measure_speed(dataset, processes)
                print(f"    {processes} reader processes: {speed:.0f} samples per second", flush=True)
            print()
    names = list(everything)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            if everything[first] & everything[second]:
                print(f"PROBLEM  {first} and {second} share seeds")
                failed = True
    print("FAIL" if failed or not everything else "PASS")
    return 1 if failed or not everything else 0


if __name__ == "__main__":
    sys.exit(main())
