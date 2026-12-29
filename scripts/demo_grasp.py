"""Pick objects from random poses, place them at random goals and report the result.

Five objects are held with the fingers. For the others, a trial also takes the suction or magnet
tool from the dock and returns it. Every trial starts with the arm in `ready`. Failed trials are not repeated.
Run from any folder:
python scripts/demo_grasp.py [--headless] [--objects NAME ...] [--count 50] [--seed 0] [--jobs 8]
"""

import argparse
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco.viewer
import numpy as np
import yaml

from demo_trajectory import RealTimeView
from rivet.control import ArmLimits, IkSolver
from rivet.grasping import (
    ArmMover,
    PickPlace,
    PickPlaceResult,
    Stopped,
    ToolChanger,
    ToolPlace,
    load_attachments,
    load_grasps,
)
from rivet.planning import PathPlanner
from rivet.sim import TOOLS, Robot, load_objects, sample_start_pose

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCENE = "scenes/bench.xml"
REST_TIME_S = 1.0            # pause before and after each trial
MAX_GOAL_ERROR_M = 0.02
MAX_TILT_RAD = math.radians(5.0)  # an upright object that leans further has tipped over
REQUIRED_SUCCESS_RATE = 0.9


def load_config(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


class Trials:
    """Runs trials with one object and measures them from outside the controller."""

    def __init__(self, name):
        configs = {n: load_config(n) for n in ("grasping", "ik", "motion", "objects", "planning")}
        self.item = load_objects(configs["objects"])[name]
        self.grasp = load_grasps(configs["grasping"]).get(name)
        self.attachment = load_attachments(configs["grasping"]).get(name)
        self.placement = configs["objects"]["placement"]
        self.robot = Robot(SCENE, [name])
        self.view = RealTimeView(self.robot, None)
        self.limits = ArmLimits.from_config(configs["motion"]["arm_limits"])
        self.mover = ArmMover(
            self.robot,
            IkSolver(configs["ik"]),
            PathPlanner(self.robot, configs["planning"]),
            self.limits,
            configs,
            self.watch,
        )
        self.pick_place = PickPlace(self.mover, configs["grasping"]["pick_place"])
        self.changer = ToolChanger(self.mover, configs["grasping"]["tools"])
        self.tool_place = ToolPlace(self.mover, configs["grasping"])
        model = self.robot.model
        names = [model.geom(g).name for g in range(model.ngeom)]
        bodies = [model.body(b).name for b in model.geom_bodyid]
        is_finger = np.array([b.startswith("finger_") for b in bodies])
        is_object = np.array([b == name for b in bodies])
        is_bench = np.array([n == "bench_top" for n in names])
        is_tool = np.array([b in TOOLS for b in bodies])
        is_dock = np.array([b == "tool_dock" for b in bodies])
        used = self.attachment.tool if self.attachment else None
        is_used_tool = np.array([b == used for b in bodies])
        self.may_touch = np.outer(is_object, is_bench) | np.outer(is_tool, is_dock)
        self.may_touch |= np.outer(is_finger, is_used_tool if used else is_object)
        self.may_touch |= np.outer(is_used_tool, is_object)
        self.may_touch |= self.may_touch.T

    def watch(self):
        """Called after every physics step."""
        geoms = self.robot.data.contact.geom[: self.robot.data.ncon]
        for a, b in geoms[~self.may_touch[geoms[:, 0], geoms[:, 1]]]:
            model = self.robot.model
            bodies = [model.body(model.geom_bodyid[g]).name for g in (a, b)]
            self.collisions.add(" and ".join(model.geom(g).name or n for g, n in zip((a, b), bodies)))
        self.speed_ratio = max(
            self.speed_ratio, (np.abs(self.robot.arm_speeds_rad_s) / self.limits.speed_rad_s).max()
        )
        self.steps += 1
        return self.view.update()

    def rest(self):
        for _ in range(round(REST_TIME_S / self.robot.model.opt.timestep)):
            self.robot.step()
            if not self.watch():
                raise Stopped

    def move_object(self, goal, goal_yaw, rng):
        """One complete move. With a tool, it includes both tool changes."""
        if self.attachment is None:
            return self.pick_place.run(self.item.name, self.grasp, goal, goal_yaw, rng)
        self.mover.sync()
        picked_up = self.changer.pick_up(self.attachment.tool, rng)
        if not picked_up.success:
            return PickPlaceResult(False, f"tool pick-up: {picked_up.reason}")
        result = self.tool_place.run(self.item, self.attachment, goal, goal_yaw, rng)
        if result.success:
            returned = self.changer.return_tool(rng)
            if not returned.success:
                return PickPlaceResult(False, f"tool return: {returned.reason}", result.slip_m)
        return result

    def run(self, seed):
        robot, name = self.robot, self.item.name
        rng = np.random.default_rng(seed)
        robot.reset("ready")
        robot.set_object_pose(name, *sample_start_pose(self.item, robot, self.placement, rng))
        goal, goal_yaw = sample_start_pose(self.item, robot, self.placement, rng)
        self.collisions, self.speed_ratio, self.steps = set(), 0.0, 0
        self.rest()
        result = self.move_object(goal, goal_yaw, rng)
        time_s = self.steps * robot.model.opt.timestep - REST_TIME_S
        self.rest()

        position, rotation = robot.object_pose(name)
        error = float(np.linalg.norm(position - goal))
        turned = (math.atan2(rotation[1, 0], rotation[0, 0]) - goal_yaw + math.pi) % (2 * math.pi) - math.pi
        if not result.success:
            outcome = result.reason
        elif self.collisions:
            outcome = "collision"
        elif self.speed_ratio > 1.0:
            outcome = "too fast"
        elif self.item.upright and rotation[2, 2] < math.cos(MAX_TILT_RAD):
            outcome = "tipped over"
        elif error > MAX_GOAL_ERROR_M:
            outcome = "far from the goal"
        elif robot.finger_touch_n.any() or self.changer.held_tool is not None:
            outcome = "not released"
        else:
            outcome = "placed"
        return {
            "seed": seed,
            "outcome": outcome,
            "collisions": sorted(self.collisions),
            "error_m": error,
            "turned_rad": abs(turned),
            "slip_m": result.slip_m,
            "speed_ratio": self.speed_ratio,
            "time_s": time_s,
        }


def run_batch(name, seeds):
    trials = Trials(name)
    return [trials.run(seed) for seed in seeds]


def report(name, results):
    placed = [r for r in results if r["outcome"] == "placed"]
    line = f"{name:<16}{f'{len(placed)}/{len(results)}':>8}"
    if placed:
        line += (
            f"{1000 * np.mean([r['error_m'] for r in placed]):>8.1f}"
            f"{1000 * max(r['error_m'] for r in placed):>8.1f}"
            f"{math.degrees(max(r['turned_rad'] for r in placed)):>8.1f}"
            f"{1000 * max(r['slip_m'] for r in placed):>8.1f}"
            f"{100 * max(r['speed_ratio'] for r in placed):>8.1f}"
            f"{np.mean([r['time_s'] for r in placed]):>8.1f}"
        )
    print(line)
    for outcome, count in Counter(r["outcome"] for r in results if r["outcome"] != "placed").items():
        seeds = [r["seed"][1] for r in results if r["outcome"] == outcome]
        touched = sorted({c for r in results if r["outcome"] == outcome for c in r["collisions"]})
        print(f"    {count} x {outcome}, trials {seeds}" + (f": {', '.join(touched)}" if touched else ""))
    return len(placed) >= REQUIRED_SUCCESS_RATE * len(results)


def main():
    parser = argparse.ArgumentParser(description="Pick and place demo")
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    parser.add_argument("--objects", nargs="+", help="default: all training objects")
    parser.add_argument("--count", type=int, help="trials per object; default 50, or 1 with a window")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    args = parser.parse_args()
    count = args.count or (50 if args.headless else 1)
    items = load_objects(load_config("objects"))
    names = args.objects or [name for name, item in items.items() if not item.held_back]
    seeds = [(args.seed, i) for i in range(count)]

    print(
        f"{'object':<16}{'placed':>8}{'error':>8}{'error':>8}{'turn':>8}{'slip':>8}{'speed':>8}{'time':>8}\n"
        f"{'':<16}{'':>8}{'mean mm':>8}{'max mm':>8}{'max deg':>8}{'max mm':>8}{'% lim':>8}{'mean s':>8}"
    )
    passed = True
    if args.headless:
        batches = [seeds[i :: args.jobs] for i in range(min(args.jobs, count))]
        with ProcessPoolExecutor(args.jobs) as pool:
            jobs = {name: [pool.submit(run_batch, name, batch) for batch in batches] for name in names}
            for name, parts in jobs.items():
                results = sorted((r for part in parts for r in part.result()), key=lambda r: r["seed"])
                passed &= report(name, results)
        return 0 if passed else 1

    for name in names:
        trials = Trials(name)
        with mujoco.viewer.launch_passive(trials.robot.model, trials.robot.data) as viewer:
            trials.view = RealTimeView(trials.robot, viewer)
            try:
                results = [trials.run(seed) for seed in seeds]
            except Stopped:
                print(f"{name:<16}window closed")
                continue
        report(name, results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
