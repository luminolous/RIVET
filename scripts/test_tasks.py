"""M3 acceptance test: fetch, sort and tidy in random scenes, judged from the final object poses.

Four groups: every task with 3 to 5 random objects, and tidy with all ten training objects. Prints
every failed scene with its cause. Held-back objects do not appear.
Run from any folder:
python scripts/test_tasks.py [--count 50] [--seed 900] [--jobs 8]
"""

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from demo_tasks import REQUIRED_SUCCESS_RATE, run_scene

GROUPS = {
    "fetch": ("fetch", "some"),
    "sort": ("sort", "some"),
    "tidy": ("tidy", "some"),
    "tidy, all objects": ("tidy", "all"),
}
# Causes and the words that show them, in the order in which they are looked for. A drop often tips
# the object over as well, for example, and then the drop is the cause.
CAUSES = {
    "collision": ("collision:",),
    "wrong object": ("was moved, but not named",),
    "drop": ("dropped",),
    "missed grasp": ("missed grasp",),
    "no plan": ("no collision-free path", "no way to move", "out of reach", "no free slot"),
    "timeout": ("timeout",),
    "tipped over": ("tipped over",),
    "too fast": ("too fast",),
}


def find_cause(result):
    """Main cause of a failed scene, or None if the scene succeeded."""
    if not result["problems"]:
        return None
    text = "; ".join(result["problems"] + result["failed_moves"])
    for cause, words in CAUSES.items():
        if any(word in text for word in words):
            return cause
    return "wrong place"


def report(name, results):
    good = sum(not r["problems"] for r in results)
    times = [r["time_s"] for r in results]
    print(
        f"{name:<20}{f'{good}/{len(results)}':>9}{sum(r['moves'] for r in results):>8}"
        f"{sum(r['repeats'] for r in results):>9}{1000 * max(r['slip_m'] for r in results):>9.1f}"
        f"{100 * max(r['speed_ratio'] for r in results):>8.1f}{np.mean(times):>9.1f}{max(times):>8.1f}"
    )
    for r in results:
        if r["problems"]:
            print(f"    scene {r['index']}, {r['command']}: {find_cause(r)} ({'; '.join(r['problems'])})")
    sys.stdout.flush()
    return good >= REQUIRED_SUCCESS_RATE * len(results)


def main():
    parser = argparse.ArgumentParser(description="M3 acceptance test")
    parser.add_argument("--count", type=int, default=50, help="scenes per group")
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    args = parser.parse_args()
    if args.count < 1 or args.jobs < 1:
        parser.error("--count and --jobs must be at least 1")

    print(f"{len(GROUPS)} groups, {args.count} scenes each, seed {args.seed}\n")
    print(
        f"{'group':<20}{'success':>9}{'moves':>8}{'repeats':>9}{'slip':>9}{'speed':>8}{'time':>9}{'time':>8}\n"
        f"{'':<20}{'':>9}{'':>8}{'':>9}{'max mm':>9}{'% lim':>8}{'mean s':>9}{'max s':>8}",
        flush=True,
    )
    started = time.monotonic()
    below, everything = [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {
            name: [pool.submit(run_scene, task, mode, args.seed, i) for i in range(args.count)]
            for name, (task, mode) in GROUPS.items()
        }
        for name, scenes in jobs.items():
            results = [scene.result() for scene in scenes]
            if not report(name, results):
                below.append(name)
            everything += results

    outcomes = Counter(find_cause(r) for r in everything)
    succeeded = outcomes.pop(None, 0)
    causes = ", ".join(f"{count} x {cause}" for cause, count in outcomes.most_common()) or "none"
    repeats = Counter(move.split(": ", 1)[1] for r in everything for move in r["failed_moves"])
    failed_moves = ", ".join(f"{count} x {reason}" for reason, count in repeats.most_common()) or "none"
    print(f"\nsucceeded      {succeeded}/{len(everything)}")
    print(f"failures       {causes}")
    print(f"failed moves   {failed_moves}, including those that worked when repeated")
    print(f"joint speed    at most {100 * max(r['speed_ratio'] for r in everything):.1f}% of the design limits")
    print(f"run time       {(time.monotonic() - started) / 60:.1f} min")
    limit = f"at least {100 * REQUIRED_SUCCESS_RATE:.0f}% per group"
    print(f"FAIL  below {limit}: {', '.join(below)}" if below else f"PASS  {limit}")
    return 1 if below else 0


if __name__ == "__main__":
    sys.exit(main())
