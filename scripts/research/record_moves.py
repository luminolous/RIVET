"""Record new moves of the classical controller for the offline measures of stage A.

Run from any folder:
python scripts/research/record_moves.py [--jobs 8] [--trial]
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from study import check_repository, load_config, results_folder, study, unused_seeds, write_provenance

from rivet.data import DATA_CONFIG_NAMES, Collector, EpisodeWriter

_collector = None


def recording_configs(entry):
    """The configs of the dataset, but for fetch only and with seeds of this study."""
    configs = {name: load_config(name) for name in (*DATA_CONFIG_NAMES, "dataset")}
    split = {"first_seed": entry["first_seed"], "max_commands": entry["count"]}
    configs["dataset"] |= {"splits": {"research": split}, "cycle": [{"task": "fetch", "mode": "some"}]}
    return configs


def collect(job):
    global _collector
    seed, entry = job
    if _collector is None:
        _collector = Collector(recording_configs(entry))
    return seed, *_collector.collect(seed)


def main():
    parser = argparse.ArgumentParser(description="Record moves for the offline measures")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--trial", action="store_true", help="a few moves that count for nothing")
    args = parser.parse_args()
    check_repository(args.trial)
    entry = study()["scene_sets"]["trial"] if args.trial else study()["recordings"]
    folder = results_folder("recordings", trial=args.trial)
    if folder.exists():
        raise SystemExit(f"{folder} exists already; results are never overwritten")
    started, path = time.monotonic(), folder / "moves.h5"
    with EpisodeWriter(path, recording_configs(entry)) as writer, ProcessPoolExecutor(args.jobs) as pool:
        problems = []
        for seed, summary, episodes in pool.map(collect, [(seed, entry) for seed in unused_seeds(entry)]):
            writer.add(seed, summary, episodes)
            problems += [f"{seed}: {summary['problem']}"] * bool(summary["problem"])
    write_provenance(folder, [path], discarded=problems)
    print(f"{entry['count'] - len(problems)} of {entry['count']} moves kept, {time.monotonic() - started:.0f} s")
    print("\n".join(problems))
    return 0


if __name__ == "__main__":
    sys.exit(main())
