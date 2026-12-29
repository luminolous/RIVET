"""Measure how well the object finders locate the object of each recorded move, at every step.

Uses the validation part of the dataset. Exact poses are only compared with, never given to the network.
Writes one row per step and camera to `accuracy.csv` in the run folder of each finder.
Run from any folder:
python scripts/check_finder.py [--cameras wrist_cam overhead_cam] [--every 1] [--threads 6]
"""

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np
import torch

from check_tasks import load_config
from record_dataset import REPOSITORY
from rivet.control import HandKinematics
from rivet.policy.images import Cameras
from rivet.policy.finder_training import WRIST, FinderSamples, kind_of, load_finder
from train_policy import RUNS

NEAR_M = 0.12  # hand to object; from here on, the hand goes straight down
HOLDING_N = 0.2  # all three fingers, as in configs/grasping.yaml
PHASES = ("first second", "on the way", "near", "held", "released")


def measure(camera, every):
    config, observation = load_config("finder"), load_config("observation")
    file = REPOSITORY / load_config("dataset")["folder"] / "validation.h5"
    samples = FinderSamples(file, camera, config, observation)
    finder, views, hand = load_finder(RUNS / f"finder_{camera}" / "finder.pt"), Cameras(observation), HandKinematics()
    rows = []
    for episode, info in enumerate(samples.data.infos):
        begin, end = samples.starts[episode : episode + 2]
        moment = [samples.data[int(i)] for i in range(begin, end)]
        names = list(info["objects"])
        copies = [i for i, name in enumerate(names) if kind_of(name, samples.kinds) == info["kind"]]
        target, kind = names.index(info["object"]), samples.kinds.index(info["kind"])
        order = config["symmetry"][info["kind"]]
        chosen = range(0, len(moment), every)
        found = finder.find(torch.tensor(np.stack([moment[i][camera] for i in chosen])))
        was_held = False
        touches = [m["finger_touch_n"].min() > HOLDING_N for m in moment]
        for number, i in enumerate(chosen):
            sample = moment[i]
            arm, poses = sample["arm_positions_rad"], sample["object_poses"]
            position, rotation = hand.pose(arm)
            held = touches[i]
            was_held = was_held or any(touches[: i + 1])
            near = np.linalg.norm(position - poses[target, :3]) < NEAR_M
            phase = "held" if held else "released" if was_held else "near" if near else PHASES[i >= 10]
            _, inside, angles = samples.answers(arm, poses)
            pixel = found.pixels[number, kind].numpy()
            height = poses[target, 2] if camera == WRIST and held else 0.0
            place = views.view(camera, arm).on_plane(pixel[None], height)[0]
            errors = {c: np.linalg.norm(place[:2] - poses[c, :2]) * 1e3 for c in copies}
            nearest = min(errors, key=errors.get)
            turn = ""
            if order:
                code = found.direction[number, kind].numpy()
                off = (np.arctan2(code[1], code[0]) / order - angles[nearest] + np.pi / order) % (2 * np.pi / order)
                turn = round(float(abs(np.degrees(off - np.pi / order))), 2)
            rows.append(
                {
                    "episode": episode,
                    "step": i,
                    "task": info["task"],
                    "kind": info["kind"],
                    "phase": phase,
                    "in_image": bool(inside[target]),
                    "confidence": round(float(found.confidence[number, kind]), 4),
                    "error_mm": round(float(errors[nearest]), 2),
                    "error_deg": turn,
                }
            )
    return rows


def line(rows):
    seen = [r for r in rows if r["in_image"]]
    if not seen:
        return f"{len(rows):>6}  never in the image"
    place = np.array([r["error_mm"] for r in seen])
    turn = np.array([r["error_deg"] for r in seen if r["error_deg"] != ""])
    text = f"{len(rows):>6}{len(seen) / len(rows):>7.0%}{np.median(place):>8.1f}{np.quantile(place, 0.9):>8.1f}"
    text += f"{(place < 5).mean():>8.0%}{(place < 10).mean():>8.0%}"
    return text + (f"{np.median(turn):>9.1f}{np.quantile(turn, 0.9):>8.1f}" if len(turn) else f"{'-':>9}{'-':>8}")


def main():
    parser = argparse.ArgumentParser(description="Accuracy of the object finders")
    parser.add_argument("--cameras", nargs="+", default=("wrist_cam", "overhead_cam"))
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    head = f"{'steps':>22}{'seen':>7}{'mm med':>8}{'mm p90':>8}{'<5 mm':>8}{'<10 mm':>8}{'deg med':>9}{'deg p90':>8}"
    for camera in args.cameras:
        rows = measure(camera, args.every)
        with (RUNS / f"finder_{camera}" / "accuracy.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        groups = defaultdict(list)
        for row in rows:
            groups[row["phase"]].append(row)
        print(f"\n{camera}: object of the move, {rows[-1]['episode'] + 1} validation moves\n{head}")
        for phase in PHASES:
            print(f"{phase:<16}{line(groups[phase])}")
        close = "near" if camera == WRIST else "first second"
        print(f"\n  by kind, {close}")
        for kind in sorted({row["kind"] for row in groups[close]}):
            print(f"  {kind:<14}{line([row for row in groups[close] if row['kind'] == kind])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
