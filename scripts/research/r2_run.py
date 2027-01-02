"""Do the runs of study R2 in the order of the plan. The same command goes on after an interruption.

python scripts/research/r2_run.py --stage check|main [--threads 6]
`check` trains and judges the technical policies, with the fallback if its rule asks for it. `main` trains
the 28 policies, always the two of a pair together, and evaluates them after all trainings are finished.
Nothing that is printed tells a result.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from r2_study import (
    TrainingState,
    check_part,
    check_policies,
    decided_joint_noise,
    held,
    main_policies,
    results,
    run_name,
    settings,
)
from study import check_repository

SCRIPTS = Path(__file__).resolve().parent
WAIT_S = 2.0
# Processes of each of the two evaluations. With finders, each needs about 1 GB, and more than 6 together
# once ran out of memory.
JOBS = {"exact": 7, "finders": 3}


def start(script, *arguments, log):
    """A script in a process of its own. What it prints goes to a file."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as file:
        command = [sys.executable, str(SCRIPTS / script), *map(str, arguments)]
        return subprocess.Popen(command, stdout=file, stderr=subprocess.STDOUT)


def train_together(part, policies, noise, threads):
    """Train policies at the same time until all are finished. A failed one is done once more.

    `settle` notes what was broken, puts its folder aside, and stops the study after the second failure.
    """
    states = {p: TrainingState(results(part, run_name(*p, noise))) for p in policies}
    while missing := [p for p in policies if states[p].settle()]:
        running = {}
        for sight, speeds, seed in missing:
            name = run_name(sight, speeds, seed, noise)
            arguments = ["--sight", sight, *["--speeds"] * speeds, "--seed", seed, "--part", part, "--threads", threads]
            running[sight, speeds, seed] = start("r2_train.py", *arguments, log=results("logs") / f"{part}_{name}.txt")
        while running:
            # Each is noted as soon as it ends, in case the laptop goes off before the other one is done.
            for policy in [p for p, process in running.items() if process.poll() is not None]:
                states[policy].note_exit(running.pop(policy).poll())
            time.sleep(WAIT_S if running else 0)
        for policy in missing:
            if (found := states[policy].read()) in ("new", "running"):
                raise SystemExit(f"{states[policy].name} did not end by itself; see its log, then start this command again")
            if found == "failed":
                print(f"{states[policy].name} failed", flush=True)


def evaluate_together(part, policies, noise):
    """Evaluate policies at the same time."""
    names = [run_name(*p, noise) for p in policies]
    log = results("logs")
    running = [
        start("r2_evaluate.py", "--part", part, "--name", n, "--jobs", JOBS[p[0]], log=log / f"evaluate_{part}_{n}.txt")
        for n, p in zip(names, policies)
    ]
    codes = [process.wait() for process in running]  # of all, before anything stops
    if any(codes):
        raise SystemExit(f"the evaluation of {' or '.join(names)} did not end well; see {log}")


def pairs(policies):
    return [policies[i : i + 2] for i in range(0, len(policies), 2)]


def tell(text, started):
    print(f"{(time.monotonic() - started) / 3600:5.1f} h  {text}", flush=True)


def work_through(part, policies, noise, threads, started):
    for pair in pairs(policies):
        train_together(part, pair, noise, threads)
        tell(f"trained: {', '.join(run_name(*p, noise) for p in pair)}", started)
    for pair in pairs(policies):
        evaluate_together(part, pair, noise)
        tell(f"evaluated: {', '.join(run_name(*p, noise) for p in pair)}", started)


def do_main(threads, started):
    noise = decided_joint_noise()
    print(f"joint error in training: {noise} rad", flush=True)
    work_through("main", main_policies(), noise, threads, started)


def do_check(threads, started):
    for noise in (0.0, settings()["checks"]["fallback_joint_noise_rad"]):
        part = check_part(noise)
        verdict = results(part) / "verdict" / "verdict.json"
        if not verdict.exists():
            work_through(part, check_policies(noise), noise, threads, started)
            command = [sys.executable, str(SCRIPTS / "r2_check.py"), *["--joint-noise"] * bool(noise)]
            subprocess.run(command, check=True)
        if json.loads(verdict.read_text(encoding="utf-8"))["next"] in ("go on", "stop"):
            return


def main():
    parser = argparse.ArgumentParser(description="Do the runs of study R2")
    parser.add_argument("--stage", choices=("check", "main"), required=True)
    parser.add_argument("--threads", type=int, default=6, help="of each of the two trainings")
    args = parser.parse_args()
    check_repository(trial=False)
    missing = [p for p in (results("recordings"), results("estimates")) if not p.exists()]
    if missing:
        raise SystemExit(f"{missing[0]} is missing; run r2_data.py first")
    with held(results("states") / "run.lock", "r2_run.py"):
        (do_main if args.stage == "main" else do_check)(args.threads, time.monotonic())
    return 0


if __name__ == "__main__":
    sys.exit(main())
