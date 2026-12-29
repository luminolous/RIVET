"""Let the robot fetch, sort or tidy in random scenes, and judge the result.

Without --headless, every scene is shown in a window. Run from any folder:
python scripts/demo_tasks.py [--task fetch|sort|tidy] [--objects some|all] [--seed 0] [--count 1]
python scripts/demo_tasks.py --headless [--count 50] [--jobs 8]
Without --task, all three tasks are run. `--objects all` puts all ten training objects on the bench.
"""

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import mujoco.viewer
import numpy as np

from check_tasks import SCENE, draw_scene, load_config
from demo_trajectory import RealTimeView
from rivet.control import ArmLimits, IkSolver
from rivet.grasping import ArmMover, Stopped, load_grasps
from rivet.planning import PathPlanner
from rivet.sim import Robot, load_objects
from rivet.tasks import MODES, TASKS, ContactMonitor, TaskRunner, find_problems, load_layout, read_poses

REST_TIME_S = 1.0  # before and after each task
REQUIRED_SUCCESS_RATE = 0.9


def rest(robot, view):
    for _ in range(round(REST_TIME_S / robot.model.opt.timestep)):
        robot.step()
        if not view.update():
            raise Stopped


def describe(command):
    return command.task if command.kind is None else f"{command.task} {command.kind} to {command.place}"


def run_scene(task, mode, seed, index, viewer_for=None):
    """Run one task and return everything that was measured. `viewer_for` opens a window."""
    configs = {n: load_config(n) for n in ("grasping", "ik", "motion", "objects", "planning", "tasks")}
    scene = draw_scene(task, (seed, index), mode)
    robot = Robot(SCENE, scene.kinds)
    for name, start in scene.starts.items():
        robot.set_object_pose(name, *start)
    layout, items = load_layout(configs["tasks"]), load_objects(configs["objects"])
    limits = ArmLimits.from_config(configs["motion"]["arm_limits"])
    monitor = ContactMonitor(robot, limits.speed_rad_s)
    view = RealTimeView(robot, viewer_for(robot) if viewer_for else None)

    def on_step():
        monitor.update(runner.moving)
        return view.update()

    planner = PathPlanner(robot, configs["planning"])
    mover = ArmMover(robot, IkSolver(configs["ik"]), planner, limits, configs, on_step)
    runner = TaskRunner(mover, layout, load_grasps(configs["grasping"]), configs)
    rest(robot, view)
    before = read_poses(robot)
    result = runner.run(scene.command, scene.kinds, np.random.default_rng((seed, index, 1)))
    rest(robot, view)
    problems = find_problems(
        scene.command, layout, items, scene.kinds, before, read_poses(robot), configs["tasks"]
    )
    if not result.finished:
        problems.insert(0, result.reason)
    if monitor.collisions:
        problems.append(f"collision: {', '.join(sorted(monitor.collisions))}")
    if monitor.speed_ratio > 1.0:
        problems.append("too fast")
    return {
        "index": index,
        "command": describe(scene.command),
        "problems": problems,
        "moves": len(result.moves),
        "repeats": result.repeats,
        "failed_moves": [f"{m.name}: {m.reason}" for m in result.moves if m.reason != "placed"],
        "slip_m": max((move.slip_m for move in result.moves), default=0.0),
        "speed_ratio": monitor.speed_ratio,
        "time_s": result.time_s,
    }


def report(task, results):
    good = [r for r in results if not r["problems"]]
    print(
        f"{task:<8}{f'{len(good)}/{len(results)}':>9}{sum(r['moves'] for r in results):>7}"
        f"{sum(r['repeats'] for r in results):>9}{1000 * max(r['slip_m'] for r in results):>8.1f}"
        f"{100 * max(r['speed_ratio'] for r in results):>8.1f}{np.mean([r['time_s'] for r in results]):>8.1f}"
        f"{max(r['time_s'] for r in results):>8.1f}",
        flush=True,
    )
    for r in results:
        if r["problems"]:
            print(f"    scene {r['index']}, {r['command']}: {'; '.join(r['problems'])}")
    repeated = Counter(reason for r in results if not r["problems"] for reason in r["failed_moves"])
    for reason, count in repeated.items():
        print(f"    {count} x repeated after {reason}")
    return len(good) >= REQUIRED_SUCCESS_RATE * len(results)


def show(tasks, args):
    for task in tasks:
        for index in range(args.count or 1):
            print(describe(draw_scene(task, (args.seed, index), args.objects).command), flush=True)
            viewers = []

            def open_viewer(robot):
                viewers.append(mujoco.viewer.launch_passive(robot.model, robot.data))
                return viewers[0]

            try:
                result = run_scene(task, args.objects, args.seed, index, open_viewer)
                print(f"    {'; '.join(result['problems']) or 'success'}, {result['time_s']:.0f} s")
            except Stopped:
                print("    window closed")
            finally:
                for viewer in viewers:
                    viewer.close()


def main():
    parser = argparse.ArgumentParser(description="Fetch, sort and tidy demo")
    parser.add_argument("--task", choices=TASKS, help="default: all three")
    parser.add_argument("--objects", choices=MODES, default="some", help="3 to 5 random objects, or all ten")
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    parser.add_argument("--count", type=int, help="scenes per task; default 50, or 1 with a window")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    args = parser.parse_args()
    tasks = [args.task] if args.task else TASKS
    if not args.headless:
        show(tasks, args)
        return 0

    begin = time.perf_counter()
    print(f"{'task':<8}{'success':>9}{'moves':>7}{'repeats':>9}{'slip':>8}{'speed':>8}{'time':>8}{'time':>8}")
    print(f"{'':<8}{'':>9}{'':>7}{'':>9}{'max mm':>8}{'% lim':>8}{'mean s':>8}{'max s':>8}")
    passed = True
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {
            task: [pool.submit(run_scene, task, args.objects, args.seed, i) for i in range(args.count or 50)]
            for task in tasks
        }
        for task, scenes in jobs.items():
            passed &= report(task, [scene.result() for scene in scenes])
    print(f"finished in {time.perf_counter() - begin:.0f} s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
