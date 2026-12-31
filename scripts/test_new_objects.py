"""How the image policy deals with objects that it has never seen (M7.1).

One new object lies on the bench and has to be fetched. The policy is told the name of a similar known object, because
it has no name for the new one. For comparison, the classical controller fetches the new object from the same start
with its exact pose, and the policy fetches the known object alone on the bench. There is no pass limit. All settings
are in `configs/new_objects.yaml`. The test is run once: every scene is saved as soon as it ends, and a saved scene is
never run again. It starts only if the checkpoint is the frozen one and all code, settings and models are committed.
Run from any folder:
python scripts/test_new_objects.py --rehearse [--count 5] [--jobs 6]
python scripts/test_new_objects.py --final [--jobs 6]
Results go to `outputs/new_objects/<rehearsal|test>/`: one file per scene, `scenes.csv` and `summary.json`.
"""

from evaluate_policy import prepare  # first, because it limits the threads of the libraries

import argparse
import csv
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from check_tasks import load_config
from demo_policy import RecordingEnv
from record_dataset import REPOSITORY
from rivet.data import DATA_CONFIG_NAMES, Recorder
from rivet.policy.evaluation import admit_new_objects, draw_alone, error_before_touch, run_scene
from rivet.policy.report import success_range
from rivet.tasks import Command
from rivet.tasks.places import HAND_OVER_ZONE
from test_policy import checkpoint_of, frozen_state
from test_tasks import find_cause

FOLDER = REPOSITORY / "outputs" / "new_objects"
METHODS = ("policy", "controller", "policy, known object")

_ready = {}


def run_policy(settings, policy_settings, kind, told, seed):
    if "policy" not in _ready:
        execution, admitted = load_config(policy_settings["config"])["execution"], {}

        def make_env(configs):
            admitted.update(admit_new_objects(configs, settings["may_roll"]))
            return RecordingEnv(admitted)

        env, policy = prepare(checkpoint_of(policy_settings), execution, make_env)
        look, estimates = policy._eyes.look, []

        def remember(observation):
            known = look(observation)
            estimates.append(known["estimate"][:3].copy())
            return known

        policy._eyes.look = remember
        _ready["policy"] = env, policy, admitted, estimates
    env, policy, configs, estimates = _ready["policy"]
    estimates.clear()
    scene = draw_alone(configs, env, kind, seed)
    result = run_scene(env, policy, seed, "fetch", scene=scene, told=Command("fetch", told, HAND_OVER_ZONE))
    row, course = result["row"], result["course"]
    error_m = error_before_touch(np.stack(estimates), course["objects"][:, 0, :3], settings["moved_m"])
    row |= {"error_m": error_m, "found": error_m <= settings["found_m"]}
    about = json.dumps({"row": row, "kinds": dict(env.scene.kinds), "events": env.events}, default=to_plain)
    return row, {"frames": np.stack(env.frames), "estimates": np.stack(estimates), "about": about, **course}


def run_controller(settings, kind, seed):
    if "controller" not in _ready:
        configs = {name: load_config(name) for name in DATA_CONFIG_NAMES}
        configs = admit_new_objects(configs, settings["may_roll"]) | {"observation": {"cameras": {}}}
        env = RecordingEnv(configs)
        _ready["controller"] = env, Recorder(env, configs), configs
    env, recorder, configs = _ready["controller"]
    recording = recorder.record(seed, "fetch", scene=draw_alone(configs, env, kind, seed))
    problems = recording.problems
    cause = find_cause({"problems": problems, "failed_moves": []}) or ""
    return {
        "success": not problems, "cause": cause, "details": "; ".join(problems), "steps": len(recording.actions)
    }, {}


def file_of(folder, method, kind, seed):
    return folder / "scenes" / f"{method.replace(', ', '_').replace(' ', '_')}_{kind}_{seed}.json"


def run(job):
    """Run one scene with one method and save it. The table row is written last and marks the scene as done."""
    folder, settings, policy_settings, method, kind, told, seed = job
    if method == "controller":
        row, arrays = run_controller(settings, kind, seed)
    else:
        shown = kind if method == "policy" else told
        row, arrays = run_policy(settings, policy_settings, shown, told, seed)
    names = ("success", "cause", "details", "steps", "lifted", "found", "error_m")
    row = {"method": method, "object": kind, "told": told, "seed": seed} | {name: row.get(name, "") for name in names}
    path = file_of(folder, method, kind, seed)
    if arrays:
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
    draft = path.with_suffix(".part")
    draft.write_text(json.dumps(row, default=to_plain), encoding="utf-8")
    draft.replace(path)


def to_plain(value):
    return value.item()


def summarize(rows, pairs):
    """Success, how often the object was found and lifted, and causes, per method and object."""
    summary = {}
    for method in METHODS:
        for kind in pairs:
            group = [row for row in rows if (row["method"], row["object"]) == (method, kind)]
            solved = sum(row["success"] for row in group)
            entry = {"solved": solved, "scenes": len(group), "range": success_range(solved, len(group))}
            if method != "controller":
                entry |= {name: sum(row[name] for row in group) for name in ("found", "lifted")}
                entry["median_error_m"] = float(np.median([row["error_m"] for row in group]))
            entry["causes"] = dict(Counter(row["cause"] for row in group if not row["success"]))
            summary.setdefault(method, {})[kind] = entry
    return summary


def report(summary, pairs):
    print(f"\n{'method':<22}{'object':<14}{'told':<13}{'solved':>8}{'95% range':>11}{'found':>7}{'lifted':>8}{'error':>9}")
    for method, objects in summary.items():
        for kind, r in objects.items():
            shown = pairs[kind] if method == METHODS[2] else kind
            told = "exact pose" if method == "controller" else pairs[kind]
            low, high = r["range"]
            seen = f"{r['found']:>7}{r['lifted']:>8}{1e3 * r['median_error_m']:>6.0f} mm" if "found" in r else ""
            solved = f"{r['solved']}/{r['scenes']}"
            print(f"{method:<22}{shown:<14}{told:<13}{solved:>8}{f'{100 * low:.0f}-{100 * high:.0f}%':>11}{seen}")
            if r["causes"]:
                print("    " + ", ".join(f"{count} {cause}" for cause, count in r["causes"].items()))


def main():
    parser = argparse.ArgumentParser(description="The image policy with new objects")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--rehearse", action="store_true", help="try the script on training objects")
    which.add_argument("--final", action="store_true", help="run the test, once")
    parser.add_argument("--count", type=int, default=5, help="scenes per object of a rehearsal")
    parser.add_argument("--jobs", type=int, default=6, help="processes; each needs about 1 GB of memory")
    args = parser.parse_args()
    settings, policy_settings = load_config("new_objects"), load_config("final_test")
    state = frozen_state(policy_settings)
    if state["sha256"] != policy_settings["sha256"]:
        raise SystemExit("the checkpoint is not the frozen one")
    if args.final and state["uncommitted"]:
        raise SystemExit("commit these files first:\n" + "\n".join(state["uncommitted"]))
    folder = FOLDER / ("test" if args.final else "rehearsal")
    note = folder / "frozen.json"
    if args.final and note.exists() and json.loads(note.read_text(encoding="utf-8")) != state:
        raise SystemExit(f"the test began with another state, see {note}")
    (folder / "scenes").mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(state, indent=2), encoding="utf-8")

    pairs, first, count = settings["pairs"], settings["first_seed"], settings["scenes"]
    if args.rehearse:
        pairs, first, count = settings["rehearsal_pairs"], settings["rehearsal_first_seed"], args.count
    scenes = [(method, kind, seed) for method in METHODS for kind in pairs for seed in range(first, first + count)]
    missing = [scene for scene in scenes if not file_of(folder, *scene).exists()]
    print(f"{len(scenes)} runs from seed {first}, {len(scenes) - len(missing)} already saved", flush=True)
    started, errors = time.monotonic(), []
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {
            pool.submit(run, (folder, settings, policy_settings, method, kind, pairs[kind], seed)): (method, kind, seed)
            for method, kind, seed in missing
        }
        for number, job in enumerate(as_completed(jobs), 1):
            if job.exception() is not None:
                errors.append(f"{jobs[job]}: {job.exception()!r}")
            if number % 50 == 0:
                print(f"{number} of {len(missing)} done after {time.monotonic() - started:.0f} s", flush=True)
    if errors:
        print("\n".join(errors))
        raise SystemExit(f"{len(errors)} runs broke off without a result; nothing is reported")

    rows = [json.loads(file_of(folder, *scene).read_text(encoding="utf-8")) for scene in scenes]
    with (folder / "scenes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, pairs)
    report(summary, pairs)
    result = {"frozen": state, "pairs": pairs, "methods": summary}
    (folder / "summary.json").write_text(json.dumps(result, indent=2, default=to_plain), encoding="utf-8")
    print(f"finished in {(time.monotonic() - started) / 60:.0f} min; saved to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
