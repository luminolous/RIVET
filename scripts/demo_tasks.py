"""Let the robot fetch, sort or tidy in random scenes, and judge the result.

Without --headless, every scene is shown in a window. Run from any folder:
python scripts/demo_tasks.py [--task fetch|sort|tidy] [--objects some|all] [--seed 0] [--count 1]
python scripts/demo_tasks.py --headless [--count 50] [--jobs 8]
python scripts/demo_tasks.py --record docs/images/fetch.gif --task fetch [--speed 1]
Without --task, all three tasks are run. `--objects all` puts all ten training objects on the bench.
--record saves one scene as a GIF without a window. It needs Pillow, which comes with the `plot` extra.
"""

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from check_tasks import SCENE, draw_scene, load_config
from demo_trajectory import RealTimeView, open_viewer
from rivet.control import ArmLimits, IkSolver
from rivet.grasping import ArmMover, Stopped, load_grasps
from rivet.planning import PathPlanner
from rivet.sim import Robot, load_objects
from rivet.tasks import MODES, TASKS, ContactMonitor, TaskRunner, find_problems, load_layout, read_poses

REST_TIME_S = 1.0  # before and after each task
REQUIRED_SUCCESS_RATE = 0.9
CLIP_SIZE = (640, 360)  # width and height in pixels
CLIP_FRAME_S = 0.05  # GIF stores whole hundredths of a second


class ClipRecorder:
    """Takes pictures of the simulation from the front of the bench. Used in place of a window."""

    def __init__(self, robot, speed):
        self.robot = robot
        self.steps_per_frame = round(speed * CLIP_FRAME_S / robot.model.opt.timestep)
        self.steps = 0
        self.frames = []
        width, height = CLIP_SIZE
        self.renderer = mujoco.Renderer(robot.model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0.0, 0.27, 0.12]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.35, -90, -32

    def update(self):
        """Call after every physics step. Always returns True, because nobody can close a clip."""
        if self.steps % self.steps_per_frame == 0:
            self.renderer.update_scene(self.robot.data, self.camera)
            self.frames.append(self.renderer.render())
        self.steps += 1
        return True

    def save(self, path):
        from PIL import Image

        self.renderer.close()
        # One palette for all frames, so colours do not flicker. Half of it follows the area of each
        # colour, for smooth surfaces. For the rest every shade counts once, or small objects turn grey.
        pixels = np.concatenate([f[::2, ::2].reshape(-1, 3) for f in self.frames[::10]])
        shades = np.unique(pixels // 6, axis=0) * 6 + 3
        colours = []
        for sample in (pixels, shades.astype(np.uint8)):
            colours += Image.fromarray(sample[None]).quantize(128, kmeans=3).getpalette()[: 3 * 128]
        palette = Image.new("P", (1, 1))
        palette.putpalette(colours)
        images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        duration_ms = round(1000 * CLIP_FRAME_S)
        images[0].save(
            path, save_all=True, append_images=images[1:], duration=duration_ms, loop=0, optimize=True
        )


def rest(robot, view):
    for _ in range(round(REST_TIME_S / robot.model.opt.timestep)):
        robot.step()
        if not view.update():
            raise Stopped


def describe(command):
    return command.task if command.kind is None else f"{command.task} {command.kind} to {command.place}"


def run_scene(task, mode, seed, index, view_for=None):
    """Run one task and return everything that was measured. `view_for` makes the view."""
    configs = {n: load_config(n) for n in ("grasping", "ik", "motion", "objects", "planning", "tasks")}
    scene = draw_scene(task, (seed, index), mode)
    robot = Robot(SCENE, scene.kinds)
    for name, start in scene.starts.items():
        robot.set_object_pose(name, *start)
    layout, items = load_layout(configs["tasks"]), load_objects(configs["objects"])
    limits = ArmLimits.from_config(configs["motion"]["arm_limits"])
    monitor = ContactMonitor(robot, limits.speed_rad_s)
    view = view_for(robot) if view_for else RealTimeView(robot, None)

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

            def open_window(robot):
                viewers.append(open_viewer(robot))
                return RealTimeView(robot, viewers[0])

            try:
                result = run_scene(task, args.objects, args.seed, index, open_window)
                print(f"    {'; '.join(result['problems']) or 'success'}, {result['time_s']:.0f} s")
            except Stopped:
                print("    window closed")
            finally:
                for viewer in viewers:
                    viewer.close()


def record(task, args):
    """Save one scene as a clip. Returns True if the task succeeded."""
    recorders = []

    def start_clip(robot):
        recorders.append(ClipRecorder(robot, args.speed))
        return recorders[0]

    result = run_scene(task, args.objects, args.seed, 0, start_clip)
    recorders[0].save(args.record)
    print(f"{result['command']}: {'; '.join(result['problems']) or 'success'}, {result['time_s']:.0f} s")
    length_s = len(recorders[0].frames) * CLIP_FRAME_S
    print(f"{args.record}: {length_s:.0f} s at {args.speed}x, {args.record.stat().st_size / 1e6:.1f} MB")
    return not result["problems"]


def main():
    parser = argparse.ArgumentParser(description="Fetch, sort and tidy demo")
    parser.add_argument("--task", choices=TASKS, help="default: all three")
    parser.add_argument("--objects", choices=MODES, default="some", help="3 to 5 random objects, or all ten")
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    parser.add_argument("--count", type=int, help="scenes per task; default 50, or 1 with a window")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    parser.add_argument("--record", type=Path, metavar="FILE", help="save one scene as a GIF; needs --task")
    parser.add_argument("--speed", type=int, default=1, help="how much faster than real a clip plays")
    args = parser.parse_args()
    tasks = [args.task] if args.task else TASKS
    if args.record:
        if not args.task or args.speed < 1:
            parser.error("--record needs --task, and --speed must be at least 1")
        return 0 if record(args.task, args) else 1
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
