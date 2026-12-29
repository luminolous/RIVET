"""Drop every bench object at random poses and check that it comes to rest cleanly.

Run from any folder:  python scripts/check_objects.py [--count 20] [--seed 0] [--view]
With --view, all objects are shown at random poses and nothing is checked. Another seed gives
another layout.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np
import yaml

from demo_trajectory import RealTimeView
from rivet.sim import Robot, load_objects, sample_layout, sample_start_pose

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "objects.yaml"
SCENE = "scenes/bench_empty.xml"
DROP_HEIGHT_M = 0.002
SETTLE_TIME_S = 2.0
WATCH_TIME_S = 0.5  # at the end of the settling time; the object must not move during it
MAX_SINK_M = 0.0005
MAX_SHIFT_M = 0.002
MAX_TILT_RAD = math.radians(1.0)
MAX_CREEP_M = 0.0001


def drop(robot, name, position, yaw):
    """Drop an object and measure how it comes to rest."""
    robot.reset("ready")
    robot.set_object_pose(name, position + [0.0, 0.0, DROP_HEIGHT_M], yaw)
    dt = robot.model.opt.timestep
    robot.step(round((SETTLE_TIME_S - WATCH_TIME_S) / dt))
    before, _ = robot.object_pose(name)
    creep = 0.0
    for _ in range(round(WATCH_TIME_S / dt)):
        robot.step()
        creep = max(creep, np.linalg.norm(robot.object_pose(name)[0] - before))
    after, rotation = robot.object_pose(name)
    contacts = robot.data.contact.dist[: robot.data.ncon]
    return {
        "shift_m": np.linalg.norm(after[:2] - position[:2]),
        "sink_m": max(0.0, -contacts.min()) if len(contacts) else math.inf,
        "tilt_rad": math.acos(np.clip(rotation[2, 2], -1.0, 1.0)),
        "creep_m": creep,
    }


def check(items, placement, count, seed):
    print(
        f"{'object':<16}{'at rest':>9}{'shift':>9}{'sink':>9}{'tilt':>9}{'creep':>9}\n"
        f"{'':<16}{'':>9}{'mm':>9}{'mm':>9}{'deg':>9}{'mm':>9}"
    )
    all_passed = True
    for item in items:
        robot = Robot(SCENE, [item.name])
        rng = np.random.default_rng(seed)
        drops = [drop(robot, item.name, *sample_start_pose(item, robot, placement, rng)) for _ in range(count)]
        passed = sum(
            d["shift_m"] < MAX_SHIFT_M
            and d["sink_m"] < MAX_SINK_M
            and d["tilt_rad"] < MAX_TILT_RAD
            and d["creep_m"] < MAX_CREEP_M
            for d in drops
        )
        all_passed &= passed == count
        worst = {key: max(d[key] for d in drops) for key in drops[0]}
        print(
            f"{item.name:<16}{f'{passed}/{count}':>9}{1000 * worst['shift_m']:>9.3f}"
            f"{1000 * worst['sink_m']:>9.3f}{math.degrees(worst['tilt_rad']):>9.3f}"
            f"{1000 * worst['creep_m']:>9.4f}"
        )
    return all_passed


def show(items, placement, seed):
    robot = Robot(SCENE, [item.name for item in items])
    layout = sample_layout(items, robot, placement, np.random.default_rng(seed))
    for name, (position, yaw) in layout.items():
        robot.set_object_pose(name, position, yaw)
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        print("Close the window to exit.")
        view = RealTimeView(robot, viewer)
        while view.update():
            robot.step()


def main():
    parser = argparse.ArgumentParser(description="Bench object check")
    parser.add_argument("--count", type=int, default=20, help="drops per object")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view", action="store_true", help="show all objects instead of checking them")
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    items = list(load_objects(config).values())
    if args.view:
        show(items, config["placement"], args.seed)
        return 0
    begin = time.perf_counter()
    passed = check(items, config["placement"], args.count, args.seed)
    print(f"{'PASS' if passed else 'FAIL'}  finished in {time.perf_counter() - begin:.0f} s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
