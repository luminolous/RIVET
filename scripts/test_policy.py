"""M5 acceptance test: the image policy in new scenes, next to the classical controller.

Both start from exactly the same scenes and are judged by the same rules. The controller reads exact object
poses, the policy sees only images, robot state and the command. All settings are in `configs/final_test.yaml`.
The test scenes are run once. Every scene is saved as soon as it ends, and a saved scene is never run again:
after an interruption, the same command runs only what is missing. The test starts only if the checkpoint is the
frozen one and all code, settings and models are committed.
Run from any folder:
python scripts/test_policy.py --rehearse [--count 5] [--jobs 6]
python scripts/test_policy.py --final [--jobs 6]
Results go to `outputs/final_test/<rehearsal|test>/`: one file per scene, `summary.json` and one table per method.
"""

from evaluate_policy import prepare  # first, because it limits the threads of the libraries

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from check_tasks import load_config
from demo_policy import RecordingEnv
from record_dataset import REPOSITORY
from rivet.data import Recorder
from rivet.data.recorder import DATA_CONFIG_NAMES
from rivet.policy.evaluation import measure_jerk, run_scene
from rivet.policy.report import success_range
from rivet.tasks import TASKS
from test_tasks import find_cause
from train_policy import RUNS

FOLDER = REPOSITORY / "outputs" / "final_test"
METHODS = ("policy", "controller")
FROZEN = ("src", "scripts", "configs", "models", "assets")
TIMED_SCENES = 3
TIMED_THREADS = 4

_ready = {}


class MeasuredEnv(RecordingEnv):
    """Also keeps the joint speeds of every physics step, for the policy and for the controller."""

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.speeds = [self.robot.arm_speeds_rad_s.copy()]
        advance = self.robot.step

        def step(count=1):
            for _ in range(count):
                advance()
                self.speeds.append(self.robot.arm_speeds_rad_s.copy())

        self.robot.step = step
        return result


def checkpoint_of(settings):
    return RUNS / settings["run"] / "checkpoints" / f"step_{settings['step']:06d}.pt"


def git(*arguments):
    done = subprocess.run(["git", *arguments], cwd=REPOSITORY, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def frozen_state(settings):
    """What is tested: commit, uncommitted files and checkpoint."""
    digest = hashlib.sha256(checkpoint_of(settings).read_bytes()).hexdigest()
    changed = git("status", "--porcelain", "--", *FROZEN).splitlines()
    return {"commit": git("rev-parse", "HEAD"), "uncommitted": changed, "sha256": digest}


def run_policy(settings, task, seed):
    if "policy" not in _ready:
        execution = load_config(settings["config"])["execution"]
        _ready["policy"] = prepare(checkpoint_of(settings), execution, MeasuredEnv)
    env, policy = _ready["policy"]
    result = run_scene(env, policy, seed, task)
    about = {"row": result["row"], "kinds": dict(env.scene.kinds), "events": env.events}
    return result["row"], env, {"frames": np.stack(env.frames), "about": json.dumps(about), **result["course"]}


def run_controller(settings, task, seed):
    if "controller" not in _ready:
        configs = {name: load_config(name) for name in DATA_CONFIG_NAMES}
        configs["observation"] = {"cameras": {}}  # it does not look at images
        env = MeasuredEnv(configs)
        _ready["controller"] = env, Recorder(env, configs)
    env, recorder = _ready["controller"]
    recording = recorder.record(seed, task)
    command, problems = recording.command, recording.problems
    row = {
        "seed": seed,
        "task": command.task,
        "kind": command.kind or "",
        "place": command.place or "",
        "objects": len(env.robot.objects),
        "success": not problems,
        "cause": find_cause({"problems": problems, "failed_moves": []}) or "",
        "details": "; ".join(problems),
        "steps": len(recording.actions),
    }
    return row, env, {}


def run(job):
    """Run one scene with one method and save it. The table row is written last and marks the scene as done."""
    folder, settings, method, task, seed = job
    row, env, arrays = (run_policy if method == "policy" else run_controller)(settings, task, seed)
    row["jerk_rms"], row["jerk_99"] = measure_jerk(np.stack(env.speeds), env.robot.model.opt.timestep)
    path = file_of(folder, method, task, seed)
    if arrays:
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
    draft = path.with_suffix(".part")
    draft.write_text(json.dumps(row, default=lambda value: value.item()), encoding="utf-8")
    draft.replace(path)


def file_of(folder, method, task, seed):
    return folder / "scenes" / f"{method}_{task}_{seed}.json"


def measure_steps(settings, seeds):
    """Time of one policy step with both images, and of drawing the images, in seconds. Not in test scenes."""
    env, policy = prepare(checkpoint_of(settings), load_config(settings["config"])["execution"])
    torch.set_num_threads(TIMED_THREADS)
    act, observe, times = policy.act, env.observe, {"step": [], "images": []}

    def timed(name, function):
        def call(*arguments):
            begin = time.perf_counter()
            result = function(*arguments)
            times[name].append(time.perf_counter() - begin)
            return result

        return call

    policy.act, env.observe = timed("step", act), timed("images", observe)
    for seed in seeds:
        run_scene(env, policy, seed, "fetch")
    env.close()
    return times


def measure_gpu_memory(settings):
    """Peak GPU memory in MB for one step of the finders and the model, or None without a GPU."""
    if not torch.cuda.is_available():
        return None
    env, policy = prepare(checkpoint_of(settings), load_config(settings["config"])["execution"])
    observation, _ = env.reset(seed=0, options={"task": "fetch"})
    env.close()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for camera, finder in policy._eyes._finders.items():
            finder.cuda()(torch.as_tensor(observation[camera][None]).cuda())
    policy._model.cuda()
    policy._device = "cuda"
    command = env.scene.command
    policy.start(command.task, command.kind, command.place)
    known = {"estimate": np.zeros(7), "symmetry": 1.0, "slot": np.zeros(3)}
    policy._predict(observation, known)
    return torch.cuda.max_memory_allocated() / 1e6


def summarize(rows, settings):
    """Success, causes and jerk per method and task."""
    summary, rate = {}, load_config("environment")["policy_rate_hz"]
    for method in METHODS:
        for task in TASKS:
            group = [row for row in rows[method] if row["task"] == task]
            solved = sum(row["success"] for row in group)
            summary.setdefault(method, {})[task] = {
                "solved": solved,
                "scenes": len(group),
                "range": success_range(solved, len(group)),
                "causes": dict(Counter(row["cause"] for row in group if not row["success"])),
                "time_s": float(np.mean([row["steps"] for row in group])) / rate,
                "jerk_rms": float(np.median([row["jerk_rms"] for row in group])),
                "jerk_99": float(np.median([row["jerk_99"] for row in group])),
            }
    for task, target in settings["targets"].items():
        result = summary["policy"][task]
        result["target"], result["met"] = target, result["solved"] >= target * result["scenes"]
    return summary


def report(summary, rows, steps, memory_mb, settings):
    print(f"{'':<12}{'':<7}{'':>9}{'95%':>12}{'':>8}{'mean':>8}{'jerk':>10}{'jerk':>7}")
    print(f"{'method':<12}{'task':<7}{'solved':>9}{'range':>12}{'target':>8}{'s':>8}{'rms':>10}{'99%':>7}")
    for method, tasks in summary.items():
        for task, r in tasks.items():
            low, high = r["range"]
            solved, target = f"{r['solved']}/{r['scenes']}", f"{r['target']:.0%}" if "target" in r else ""
            print(
                f"{method:<12}{task:<7}{solved:>9}{f'{100 * low:.0f}-{100 * high:.0f}%':>12}{target:>8}"
                f"{r['time_s']:>8.1f}{r['jerk_rms']:>10.0f}{r['jerk_99']:>7.0f}"
            )
    print("jerk of the arm joints in rad/s3, median over the scenes\n")
    for method in METHODS:
        for row in rows[method]:
            if not row["success"]:
                command = " ".join(filter(None, (row["task"], row["kind"])))
                print(f"    {method} {command} {row['seed']}: {row['cause']} ({row['details']})")
    step, images = (1e3 * np.array(steps[name]) for name in ("step", "images"))
    checks = {f"{task} at least {r['target']:.0%}": r["met"] for task, r in summary["policy"].items()}
    limit = 1e3 * settings["max_step_time_s"]
    text = f"policy step {np.median(step):.0f} ms, at most {step.max():.0f} ms, limit {limit:.0f} ms"
    checks[text] = step.max() < limit
    if memory_mb is not None:
        checks[f"GPU memory for one step {memory_mb:.0f} MB"] = memory_mb < settings["gpu_memory_mb"]
    checks["every failure has a cause"] = all(r["cause"] for m in METHODS for r in rows[m] if not r["success"])
    print(f"\ndrawing both images takes {np.median(images):.0f} ms, which a real robot does not need")
    for text, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {text}")
    return checks


def main():
    parser = argparse.ArgumentParser(description="M5 acceptance test")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--rehearse", action="store_true", help="try the script on validation scenes")
    which.add_argument("--final", action="store_true", help="run the test scenes, once")
    parser.add_argument("--count", type=int, default=5, help="scenes per task of a rehearsal")
    parser.add_argument("--jobs", type=int, default=6, help="processes; each needs about 1 GB of memory")
    args = parser.parse_args()
    settings = load_config("final_test")
    state = frozen_state(settings)
    if state["sha256"] != settings["sha256"]:
        raise SystemExit("the checkpoint is not the frozen one")
    if args.final and state["uncommitted"]:
        raise SystemExit("commit these files first:\n" + "\n".join(state["uncommitted"]))
    folder = FOLDER / ("test" if args.final else "rehearsal")
    note = folder / "frozen.json"
    if args.final and note.exists() and json.loads(note.read_text(encoding="utf-8")) != state:
        raise SystemExit(f"the test began with another state, see {note}")
    (folder / "scenes").mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(state, indent=2), encoding="utf-8")

    first, count = settings["first_seed"], settings["scenes"]
    if args.rehearse:
        first, count = settings["rehearsal_first_seed"], args.count
    # Tidy takes longest, so it goes first.
    seeds = range(first, first + count)
    scenes = [(method, task, seed) for method in METHODS for task in TASKS[::-1] for seed in seeds]
    missing = [scene for scene in scenes if not file_of(folder, *scene).exists()]
    print(f"{len(scenes)} runs from seed {first}, {len(scenes) - len(missing)} already saved", flush=True)
    started, errors = time.monotonic(), []
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(run, (folder, settings, *scene)): scene for scene in missing}
        for number, job in enumerate(as_completed(jobs), 1):
            if job.exception() is not None:
                errors.append(f"{jobs[job]}: {job.exception()!r}")
            if number % 50 == 0:
                print(f"{number} of {len(missing)} done after {time.monotonic() - started:.0f} s", flush=True)
    if errors:
        print("\n".join(errors))
        raise SystemExit(f"{len(errors)} runs broke off without a result; nothing is reported")

    rows = {method: [] for method in METHODS}
    for method, task, seed in sorted(scenes):
        rows[method].append(json.loads(file_of(folder, method, task, seed).read_text(encoding="utf-8")))
    for method, table in rows.items():
        with (folder / f"{method}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, table[0])
            writer.writeheader()
            writer.writerows(table)
    first = settings["rehearsal_first_seed"]
    steps = measure_steps(settings, range(first, first + TIMED_SCENES))
    memory_mb = measure_gpu_memory(settings)
    summary = summarize(rows, settings)
    print()
    checks = report(summary, rows, steps, memory_mb, settings)
    times = {name: [float(np.median(values)), float(np.max(values))] for name, values in steps.items()}
    result = {"frozen": state, "methods": summary, "times_s": times, "gpu_memory_mb": memory_mb, "checks": checks}
    text = json.dumps(result, indent=2, default=lambda value: value.item())
    (folder / "summary.json").write_text(text, encoding="utf-8")
    print(f"finished in {(time.monotonic() - started) / 60:.0f} min; saved to {folder}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
