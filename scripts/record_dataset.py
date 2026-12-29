"""Record demonstrations of the classical controller for training.

Every command is recorded, replayed through the environment, and stored only if the replay succeeds.
A run can be stopped with Ctrl+C and continued with the same command; finished commands are skipped.
Run from any folder:
python scripts/record_dataset.py --split train|validation|test --count 600 [--jobs 8] [--folder FOLDER]
`--count` is the number of commands in the file at the end, not the number to add.
"""

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from check_tasks import load_config
from rivet.data import DATA_CONFIG_NAMES, Collector, EpisodeWriter, read_commands, split_seeds

REPOSITORY = Path(__file__).resolve().parents[1]
RUNS = REPOSITORY / "outputs" / "runs"  # training runs
CONFIGS = {name: load_config(name) for name in (*DATA_CONFIG_NAMES, "dataset")}

_collector = None


def collect(seed):
    global _collector
    if _collector is None:
        _collector = Collector(CONFIGS)  # once per process
    return seed, *_collector.collect(seed)


def main():
    parser = argparse.ArgumentParser(description="Record demonstrations")
    parser.add_argument("--split", choices=list(CONFIGS["dataset"]["splits"]), required=True)
    parser.add_argument("--count", type=int, required=True, help="commands in the file at the end")
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    parser.add_argument("--folder", type=Path, default=REPOSITORY / CONFIGS["dataset"]["folder"])
    args = parser.parse_args()
    started = time.monotonic()
    path = args.folder / f"{args.split}.h5"
    # The folder and the seed ranges may change without making the recorded data wrong.
    settings = {**CONFIGS, "dataset": {k: CONFIGS["dataset"][k] for k in ("jpeg_quality", "cycle")}}
    with EpisodeWriter(path, settings) as writer:
        done = writer.seeds
        seeds = [seed for seed in split_seeds(CONFIGS["dataset"], args.split, args.count) if seed not in done]
        print(f"{path}: {len(done)} commands there, {len(seeds)} to record", flush=True)
        with ProcessPoolExecutor(args.jobs) as pool:
            jobs = [pool.submit(collect, seed) for seed in seeds]
            try:
                for number, job in enumerate(as_completed(jobs), start=1):
                    seed, summary, episodes = job.result()
                    writer.add(seed, summary, episodes)
                    if number % 50 == 0 or number == len(jobs):
                        print(f"{number}/{len(jobs)} commands, {time.monotonic() - started:.0f} s", flush=True)
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise

    commands = read_commands(path)
    kept = [c for c in commands.values() if not c["problem"]]
    print(f"\nkept        {len(kept)}/{len(commands)} commands with {sum(c['moves'] for c in kept)} moves")
    for problem, count in Counter(c["problem"] for c in commands.values() if c["problem"]).most_common():
        print(f"discarded   {count} x {problem}")
    print(f"length      {sum(c['steps'] for c in kept)} steps")
    print(f"file size   {path.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
