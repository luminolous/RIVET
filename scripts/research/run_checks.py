"""Judge check 1 (does the instrument work?) and check 2 (technical trainings). Plan: Section 2.6.

Run from any folder, after evaluate_study.py:
python scripts/research/run_checks.py --check 1|2 [--joint-noise]
"""

import argparse
import csv
import json
import sys

import numpy as np
from evaluate_study import RELEASED
from response import check_instrument, response
from study import check_repository, results_folder, run_name, study, write_provenance


def read_scenes(folder):
    """Solved scenes of every full run, by run and seed."""
    with (folder / "scenes.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    solved = {}
    for row in rows:
        if row["full"] == "True":
            solved.setdefault(row["run"], {})[int(row["seed"])] = row["success"] == "True"
    return solved


def read_course(folder):
    with np.load(folder / "course.npz") as file:
        return {key: file[key] for key in file.files}


def judge_check_2(solved, points, settings):
    """The decisions of check 2. Both arguments are by policy: `exact_speeds`, `exact` and `wrong`."""
    checks = settings["checks"]
    share = {name: {run: float(np.mean(list(s.values()))) for run, s in runs.items()} for name, runs in solved.items()}
    works = {name: all(p["met"] for key, p in part.items() if key[0] in "234") for name, part in points.items()}
    loss = 100 * (share["exact"]["O"] - share["wrong"]["O"])
    room = 100 * (share["wrong"]["O"] - share["wrong"]["N"])
    limit = checks["weak_points"]
    return {
        "solved": share,
        "joint_error_zero_is_possible": max(share["exact"]["O"], share["exact_speeds"]["O"]) >= checks["solved_exact"],
        "wrong_level_works": share["wrong"]["O"] >= checks["solved_wrong"] and works["wrong"],
        "exact_level_can_be_measured": works["exact"] and works["exact_speeds"],
        "loss_points": loss,
        "may_be_called_weak_sight": loss >= limit - 1e-9,
        "room_for_harm_points": room,
        "harm_can_show": room >= limit - 1e-9,
    }


def main():
    parser = argparse.ArgumentParser(description="Judge the checks before the 20 trainings")
    parser.add_argument("--check", type=int, choices=(1, 2), required=True)
    parser.add_argument("--joint-noise", action="store_true", help="the repeated trainings of check 2")
    args = parser.parse_args()
    check_repository(trial=False)
    settings = study()
    if args.check == 1:
        folders = {name: results_folder("check_1", name) for name in RELEASED}
    else:
        seed, end = settings["checks"]["technical_seed"], "_joint_noise" if args.joint_noise else ""
        policies = {"exact_speeds": (0.0, True), "exact": (0.0, False), "wrong": (0.04, False)}
        folders = {
            key: results_folder("check_2", run_name(*policy, seed) + end, "check_2") for key, policy in policies.items()
        }
    courses = {name: read_course(folder) for name, folder in folders.items()}
    points = {name: check_instrument(course, settings) for name, course in courses.items()}
    step = settings["correction"]["measured_step"]
    result = {
        "points": points,
        "response_not_a_result": {
            name: {key: float(values[step]) for key, values in response(course).items()}
            for name, course in courses.items()
        },
    }
    if args.check == 1:
        result["passed"] = all(point["met"] for part in points.values() for point in part.values())
    else:
        result |= judge_check_2({n: read_scenes(f) for n, f in folders.items()}, points, settings)
    target = results_folder(f"verdict_check_{args.check}" + ("_joint_noise" if args.joint_noise else ""))
    if target.exists():
        raise SystemExit(f"{target} exists already; results are never overwritten")
    target.mkdir(parents=True)
    (target / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_provenance(target, [folder / name for folder in folders.values() for name in ("course.npz", "scenes.csv")])
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
