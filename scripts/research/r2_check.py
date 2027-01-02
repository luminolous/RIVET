"""Judge the technical check of study R2. Plan: Section 5.

python scripts/research/r2_check.py [--joint-noise]
Writes `verdict/verdict.json`. It tells only whether each point is met. R and the share of solved scenes are
neither printed nor stored, so that they cannot shape the study.
"""

import argparse
import json
import sys

import numpy as np
from r2_study import check_part, check_policies, results, run_name, settings, whole_folder, write_provenance
from response import check_instrument
from run_checks import read_course, read_scenes
from study import check_repository

TASK = "one of the two solves enough in O"


def judge(solved, points, limit, is_fallback):
    """Whether each point is met, by both policies of a kind of sight or by one of them, and what comes next.

    `solved` holds the share in O and `points` the answer of `check_instrument`, both by (sight, use_speeds).
    """
    sights = {}
    for sight in dict.fromkeys(key[0] for key in solved):
        mine = [key for key in solved if key[0] == sight]
        sights[sight] = {TASK: max(solved[key] for key in mine) >= limit - 1e-9}
        names = [name for name in points[mine[0]] if name[0] in "1234"]
        sights[sight] |= {name: all(points[key][name]["met"] for key in mine) for name in names}
    if all(all(part.values()) for part in sights.values()):
        decision = "go on"
    elif is_fallback or not all(met for part in sights.values() for name, met in part.items() if name != TASK):
        decision = "stop"
    else:
        decision = "check again with a joint error"
    return {"sights": sights, "next": decision}


def main():
    parser = argparse.ArgumentParser(description="Judge the technical check of study R2")
    parser.add_argument("--joint-noise", action="store_true", help="the second check, with a joint error")
    args = parser.parse_args()
    check_repository(trial=False)
    whole = settings()
    noise = whole["checks"]["fallback_joint_noise_rad"] if args.joint_noise else 0.0
    part = check_part(noise)
    solved, points, files = {}, {}, []
    for sight, speeds, seed in check_policies(noise):
        folder = results(part, run_name(sight, speeds, seed, noise)) / "scenes"
        solved[sight, speeds] = float(np.mean(list(read_scenes(folder)["O"].values())))
        points[sight, speeds] = check_instrument(read_course(folder), whole)
        files += [folder / "scenes.csv", folder / "course.npz"]
    verdict = judge(solved, points, whole["checks"]["solved"], args.joint_noise)
    with whole_folder(results(part) / "verdict") as folder:
        (folder / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
        write_provenance(folder, files)
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
