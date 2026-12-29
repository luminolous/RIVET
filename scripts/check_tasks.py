"""Check the task bench on paper: every slot and many random scenes, without moving the arm.

First, every slot is tested with all other slots of that place filled. Then random scenes are
tested: the objects must stay at rest, and the hand must be able to pick and place every object that
the command names. The open hand is followed along its straight line and must keep a gap to
everything except the bench and its own object.
Run from any folder:
python scripts/check_tasks.py [--objects some|all] [--count 200] [--seed 0] [--jobs 8] [--view [--task tidy]]
With --view, one random scene is shown and nothing is checked. Another seed gives another scene.
`--objects all` puts all ten training objects on the bench instead of 3 to 5 random ones.
"""

import argparse
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco.viewer
import numpy as np
import yaml

from demo_trajectory import RealTimeView
from rivet.control import ArmLimits, IkSolver, plan_line
from rivet.grasping import HandController, grasp_pose, load_grasps
from rivet.sim import ARM_JOINTS, HAND_JOINTS, Robot, load_objects
from rivet.tasks import MODES, TASKS, load_layout, sample_scene

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCENE = "scenes/bench_tasks.xml"
MIN_GAP_M = 0.003
SEEN_GAP_M = 0.02  # larger gaps are reported as this value
LINE_SAMPLES = 9
SETTLE_TIME_S = 1.0
MAX_SHIFT_M = 0.002


def load_config(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


class HandCheck:
    """Puts the open hand at grasp poses and measures the gap to everything around it."""

    def __init__(self, kinds):
        configs = {n: load_config(n) for n in ("grasping", "ik", "motion")}
        self.kinds = kinds
        self.robot = Robot(SCENE, kinds)
        self.grasps = load_grasps(configs["grasping"])
        self.hand = HandController(self.robot, configs["grasping"]["hand"])
        self.lengths_m = configs["grasping"]["pick_place"]["line_lengths_m"]
        self.solver = IkSolver(configs["ik"])
        self.limits = ArmLimits.from_config(configs["motion"]["arm_limits"])
        self.line = configs["motion"]["line"]
        self.ready = self.robot.arm_positions_rad
        model = self.robot.model
        self.bodies = np.array([model.body(b).name for b in model.geom_bodyid])
        first = model.body("base").id
        last = max(b for b in range(model.nbody) if model.body(b).name.startswith("finger_"))
        self.is_robot = (model.geom_bodyid >= first) & (model.geom_bodyid <= last)
        self.is_bench = np.array([model.geom(g).name == "bench_top" for g in range(model.ngeom)])
        # MuJoCo first compares whole bodies, so their margin must grow as well.
        model.geom_margin[self.is_robot] = SEEN_GAP_M
        model.body_margin[first : last + 1] = SEEN_GAP_M

    def gap(self, name):
        """Smallest gap between the robot and anything except the bench and the object `name`."""
        data = self.robot.data
        geoms, distances = data.contact.geom[: data.ncon], data.contact.dist[: data.ncon]
        robot = self.is_robot[geoms]
        ignored = self.is_bench[geoms].any(axis=1) | (self.bodies[geoms] == name).any(axis=1)
        relevant = distances[(robot.sum(axis=1) == 1) & ~ignored]
        return float(min(relevant, default=SEEN_GAP_M))

    def approach(self, name, position, yaw, turn, from_arm):
        """Follow the line with the open hand. Returns the smallest gap and hover pose, or None."""
        grasp = self.grasps[self.kinds[name]]
        end, rotation = grasp_pose(grasp, position, yaw, turn)
        for length in self.lengths_m:
            hover = end + [0.0, 0.0, length]
            solution = self.solver.solve_goal(hover, rotation, from_arm)
            if solution is None:
                continue
            arm = solution.arm_positions_rad
            line = plan_line(self.solver, arm, hover, end, rotation, self.limits, **self.line)
            if line is None:
                continue
            data = self.robot.data
            for joint, value in zip(HAND_JOINTS, self.hand.joint_positions(grasp.open_radius_m)):
                data.joint(joint).qpos = value
            gap = SEEN_GAP_M
            for time_s in np.linspace(0.0, line.duration_s, LINE_SAMPLES):
                for joint, value in zip(ARM_JOINTS, line.sample(time_s)[0]):
                    data.joint(joint).qpos = value
                mujoco.mj_forward(self.robot.model, data)
                gap = min(gap, self.gap(name))
            return gap, arm
        return None

    def turns(self, name):
        return np.arange(4) * math.pi / 2 if self.grasps[self.kinds[name]].round else (0.0, math.pi)

    def best(self, name, start, goal):
        """Largest gap over all hand turns, for picking at the start and placing at the goal.

        Each turn counts with its smaller gap. Returns -inf if no turn has both poses in reach.
        `start` may be None to check only the goal.
        """
        best = -math.inf
        for turn in self.turns(name):
            gap, arm = SEEN_GAP_M, self.ready
            if start is not None:
                self.robot.set_object_pose(name, *start)
                picked = self.approach(name, *start, turn, arm)
                if picked is None:
                    continue
                gap, arm = picked
            self.robot.set_object_pose(name, *goal)
            placed = self.approach(name, *goal, turn, arm)
            if placed is not None:
                best = max(best, min(gap, placed[0]))
        if start is not None:
            self.robot.set_object_pose(name, *start)
        return best


def objects_overlap(check):
    """True if two objects, or an object and a bin wall, touch each other."""
    mujoco.mj_forward(check.robot.model, check.robot.data)
    geoms = check.robot.data.contact.geom[: check.robot.data.ncon]
    return bool((~(check.is_robot[geoms] | check.is_bench[geoms]).any(axis=1)).any())


def check_slot(job):
    """One slot with the other slots of the place filled with `filler`."""
    kind, place, index, filler = job
    layout = load_layout(load_config("tasks"))
    slots = layout.slots(kind, place)
    kinds = {"target": kind}
    poses = {}
    if len(slots) > 1:
        for i, slot in enumerate(slots):
            if i != index:
                kinds[f"filler_{i}"], poses[f"filler_{i}"] = filler, slot
    elif place == layout.homes[kind]:
        for other, home in layout.homes.items():
            if other != kind and home == place:
                kinds[other], poses[other] = other, layout.slots(other, place)[0]
    check = HandCheck(kinds)
    for name, pose in poses.items():
        check.robot.set_object_pose(name, *pose)
    gap = check.best("target", None, slots[index])
    return gap if not objects_overlap(check) else -math.inf


def check_slots(pool, layout):
    jobs = []
    for kind, home in layout.homes.items():
        for place in dict.fromkeys((home, *(layout.bins if kind in layout.sortable else ()), "hand_over_zone")):
            slots = layout.slots(kind, place)
            fillers = ("screw", "nut") if len(slots) > 1 else (None,)
            jobs += [(kind, place, i, filler) for i in range(len(slots)) for filler in fillers]
    gaps = {}
    for job, gap in zip(jobs, pool.map(check_slot, jobs)):
        gaps.setdefault(job[:2], []).append(gap)
    print(f"Gaps above {1000 * SEEN_GAP_M:.0f} mm are shown as {1000 * SEEN_GAP_M:.1f}.\n")
    print(f"{'object':<16}{'place':<16}{'free':>8}{'gap mm':>9}")
    for (kind, place), values in gaps.items():
        free = sum(gap >= MIN_GAP_M for gap in values)
        gap = f"{1000 * min(values):.1f}" if min(values) > -math.inf else "none"
        print(f"{kind:<16}{place:<16}{f'{free}/{len(values)}':>8}{gap:>9}")
    return all(gap >= MIN_GAP_M for values in gaps.values() for gap in values)


def draw_scene(task, seed, mode):
    """Random scene with training objects only."""
    config = load_config("tasks")
    items = {name: item for name, item in load_objects(load_config("objects")).items() if not item.held_back}
    grasps = load_grasps(load_config("grasping"))
    rng = np.random.default_rng(seed)
    return sample_scene(task, load_layout(config), items, grasps, config["scenes"], rng, mode)


def check_scene(job):
    """Draw a scene, let it settle and check every object that the command names."""
    seed, index, mode = job
    task = TASKS[index % len(TASKS)]
    layout = load_layout(load_config("tasks"))
    scene = draw_scene(task, (seed, index), mode)

    check = HandCheck(scene.kinds)
    robot = check.robot
    margins = robot.model.geom_margin.copy()
    robot.model.geom_margin[:] = 0.0
    for name, start in scene.starts.items():
        robot.set_object_pose(name, *start)
    robot.step(round(SETTLE_TIME_S / robot.model.opt.timestep))
    shift = max(np.linalg.norm(robot.object_pose(n)[0] - p) for n, (p, _) in scene.starts.items())
    robot.model.geom_margin[:] = margins

    for name, start in scene.starts.items():
        robot.set_object_pose(name, *start)
    gaps = []
    for name, kind in scene.kinds.items():
        if scene.command.kind in (None, kind):
            goal = scene.command.place or layout.homes[kind]
            slots = layout.slots(kind, goal)
            gaps.append(max(check.best(name, scene.starts[name], slot) for slot in slots))
    return {"index": index, "task": task, "count": len(scene.kinds), "shift_m": shift, "gaps": gaps}


def check_scenes(pool, count, seed, mode):
    results = list(pool.map(check_scene, [(seed, i, mode) for i in range(count)]))
    print(f"\n{'task':<8}{'scenes':>8}{'at rest':>9}{'moves':>8}{'free':>8}{'gap mm':>9}")
    passed = True
    for task in TASKS:
        part = [r for r in results if r["task"] == task]
        if not part:
            continue
        rest = sum(r["shift_m"] < MAX_SHIFT_M for r in part)
        gaps = [gap for r in part for gap in r["gaps"]]
        free = sum(gap >= MIN_GAP_M for gap in gaps)
        smallest = f"{1000 * min(gaps):.1f}" if min(gaps) > -math.inf else "none"
        print(f"{task:<8}{len(part):>8}{f'{rest}/{len(part)}':>9}{len(gaps):>8}{free:>8}{smallest:>9}")
        blocked = [r["index"] for r in part if min(r["gaps"]) < MIN_GAP_M]
        if blocked:
            print(f"    not free in scenes {blocked}")
        passed &= rest == len(part) and not blocked
    print(f"objects per scene: {dict(sorted(Counter(r['count'] for r in results).items()))}")
    return passed


def show(task, seed, mode):
    scene = draw_scene(task, seed, mode)
    robot = Robot(SCENE, scene.kinds)
    for name, start in scene.starts.items():
        robot.set_object_pose(name, *start)
    print(f"{scene.command}\nobjects: {', '.join(scene.kinds)}\nClose the window to exit.")
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        view = RealTimeView(robot, viewer)
        while view.update():
            robot.step()


def main():
    parser = argparse.ArgumentParser(description="Task bench check")
    parser.add_argument("--objects", choices=MODES, default="some", help="3 to 5 random objects, or all ten")
    parser.add_argument("--count", type=int, default=200, help="random scenes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    parser.add_argument("--view", action="store_true", help="show one scene instead of checking")
    parser.add_argument("--task", choices=TASKS, default="tidy", help="task of the scene shown")
    args = parser.parse_args()
    if args.view:
        show(args.task, args.seed, args.objects)
        return 0
    begin = time.perf_counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        slots_free = check_slots(pool, load_layout(load_config("tasks")))
        scenes_free = check_scenes(pool, args.count, args.seed, args.objects)
    passed = slots_free and scenes_free
    print(f"{'PASS' if passed else 'FAIL'}  finished in {time.perf_counter() - begin:.0f} s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
