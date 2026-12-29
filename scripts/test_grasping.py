"""M2 acceptance test: pick and place every training object from random poses to random goals.

Prints every failure with its cause. `--held-back` tests the held-back objects instead, without a
pass limit. Those results must not be used to change any setting.
Run from any folder:
python scripts/test_grasping.py [--held-back] [--count 50] [--seed 100] [--jobs 8]
"""

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from demo_grasp import MAX_GOAL_ERROR_M, REQUIRED_SUCCESS_RATE, load_config, report, run_batch
from rivet.sim import load_objects


def main():
    parser = argparse.ArgumentParser(description="M2 acceptance test")
    parser.add_argument("--held-back", action="store_true", help="test the held-back objects instead")
    parser.add_argument("--count", type=int, default=50, help="trials per object")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    args = parser.parse_args()
    if args.count < 1 or args.jobs < 1:
        parser.error("--count and --jobs must be at least 1")

    items = load_objects(load_config("objects"))
    names = [name for name, item in items.items() if item.held_back == args.held_back]
    seeds = [(args.seed, i) for i in range(args.count)]
    batches = [seeds[i :: args.jobs] for i in range(min(args.jobs, args.count))]
    kind = "held-back" if args.held_back else "training"
    print(f"{len(names)} {kind} objects, {args.count} trials each, seed {args.seed}\n")
    print(
        f"{'object':<16}{'placed':>8}{'error':>8}{'error':>8}{'turn':>8}{'slip':>8}{'speed':>8}{'time':>8}\n"
        f"{'':<16}{'':>8}{'mean mm':>8}{'max mm':>8}{'max deg':>8}{'max mm':>8}{'% lim':>8}{'mean s':>8}",
        flush=True,
    )
    started = time.monotonic()
    below, everything = [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {name: [pool.submit(run_batch, name, batch) for batch in batches] for name in names}
        for name, parts in jobs.items():
            results = sorted((r for part in parts for r in part.result()), key=lambda r: r["seed"])
            if not report(name, results):
                below.append(name)
            sys.stdout.flush()
            everything += results

    outcomes = Counter(r["outcome"] for r in everything)
    placed = outcomes.pop("placed", 0)
    causes = ", ".join(f"{count} x {cause}" for cause, count in outcomes.most_common()) or "none"
    print(f"\nplaced        {placed}/{len(everything)}, within {1000 * MAX_GOAL_ERROR_M:.0f} mm of the goal")
    print(f"failures      {causes}")
    print(f"collisions    in {sum(bool(r['collisions']) for r in everything)} trials")
    print(f"joint speed   at most {100 * max(r['speed_ratio'] for r in everything):.1f}% of the design limits")
    print(f"run time      {(time.monotonic() - started) / 60:.1f} min")
    if args.held_back:
        print("REPORT ONLY   held-back objects have no pass limit")
        return 0
    limit = f"at least {100 * REQUIRED_SUCCESS_RATE:.0f}% per object"
    print(f"FAIL  below {limit}: {', '.join(below)}" if below else f"PASS  {limit}")
    return 1 if below else 0


if __name__ == "__main__":
    sys.exit(main())
