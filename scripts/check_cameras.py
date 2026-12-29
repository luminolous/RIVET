"""Check what the policy can see: object sizes in the images, hidden objects and rendering time.

Runs fetch scenes with all ten training objects until the object is lifted, and saves sample images to
`outputs/cameras/`.
Run from any folder:  python scripts/check_cameras.py [--count 60] [--seed 0] [--jobs 4]
"""

import argparse
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from check_tasks import SCENE, draw_scene, load_config
from demo_tasks import run_scene
from rivet.envs import Observer
from rivet.grasping import Stopped
from rivet.sim import Robot

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "cameras"
POLICY_STEP_S = 0.1
MIN_PIXELS = 8  # an object with fewer visible pixels counts as hidden
LIFTED_M = 0.005
SAMPLES = 6  # scenes that are saved as images
CAMERAS = ("overhead_cam", "wrist_cam")


def count_pixels(robot, observer, names):
    """Visible pixels of each object, as {object: {camera: pixels}}."""
    images = observer.geom_ids()
    bodies = {camera: np.where(ids >= 0, robot.model.geom_bodyid[ids], -1) for camera, ids in images.items()}
    return {
        name: {camera: int((bodies[camera] == robot.model.body(name).id).sum()) for camera in CAMERAS}
        for name in names
    }


class Watcher:
    """Looks through the cameras at the policy rate until the fetched object is lifted."""

    def __init__(self, robot, target, keep_images):
        self.robot, self.target, self.keep_images = robot, target, keep_images
        self.observer = Observer(robot, load_config("observation"))
        self.every = round(POLICY_STEP_S / robot.model.opt.timestep)
        self.steps = 0
        self.start = None
        self.pixels = []
        self.images = []
        self.render_s = []

    def update(self):
        if self.robot.object_pose(self.target)[0][2] > LIFTED_M:
            return False
        if self.steps % self.every == 0:
            begin = time.perf_counter()
            images = self.observer.images()
            self.render_s.append(time.perf_counter() - begin)
            if self.keep_images:
                self.images.append(images)
            if self.start is None:
                self.start = count_pixels(self.robot, self.observer, self.robot.objects)
            self.pixels.append(count_pixels(self.robot, self.observer, [self.target])[self.target])
        self.steps += 1
        return True


def check_scene(job):
    seed, index = job
    scene = draw_scene("fetch", (seed, index), "all")
    watchers = []

    def watch(robot):
        watchers.append(Watcher(robot, scene.command.kind, index < SAMPLES))
        return watchers[0]

    try:
        run_scene("fetch", "all", seed, index, watch)
        lifted = False
    except Stopped:
        lifted = True
    watcher = watchers[0]
    watcher.observer.close()

    # The same bench without the robot in the way, to see how large the objects really look.
    robot = Robot(SCENE, scene.kinds)
    for name, start in scene.starts.items():
        robot.set_object_pose(name, *start)
    robot.model.body("base").pos[2] += 5.0
    mujoco.mj_forward(robot.model, robot.data)
    with Observer(robot, load_config("observation")) as observer:
        clear = count_pixels(robot, observer, robot.objects)
    if watcher.images:
        save_images(index, scene.command.kind, watcher.images)
    return {
        "target": scene.command.kind,
        "clear": {name: pixels["overhead_cam"] for name, pixels in clear.items()},
        "start": watcher.start,
        "before_lift": watcher.pixels,
        "render_ms": 1000 * float(np.median(watcher.render_s)),
        "lifted": lifted,
    }


def save_images(index, target, images):
    """Overhead and wrist image at the start, halfway and just before the lift, four times enlarged."""
    from PIL import Image

    rows = []
    for moment in (images[0], images[len(images) // 2], images[-1]):
        rows.append(np.hstack([moment[camera] for camera in CAMERAS]))
    sheet = np.vstack(rows).repeat(4, axis=0).repeat(4, axis=1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(OUTPUT_DIR / f"scene_{index}_{target}.png")


def report(results):
    clear, hidden, wrist, unseen = (defaultdict(list) for _ in range(4))
    for r in results:
        for name, pixels in r["clear"].items():
            clear[name].append(pixels)
            hidden[name].append(r["start"][name]["overhead_cam"] < MIN_PIXELS)
        wrist[r["target"]].append(max(p["wrist_cam"] for p in r["before_lift"]))
        visible = [any(p[camera] >= MIN_PIXELS for camera in CAMERAS) for p in r["before_lift"]]
        unseen[r["target"]].append(POLICY_STEP_S * visible.index(True) if any(visible) else np.inf)
    print(f"{'object':<16}{'overhead':>10}{'overhead':>10}{'hidden':>9}{'wrist':>9}{'fetched':>9}{'unseen':>9}")
    print(f"{'':<16}{'min px':>10}{'median':>10}{'at start':>9}{'min px':>9}{'times':>9}{'max s':>9}")
    for name in clear:
        times = unseen[name]
        print(
            f"{name:<16}{min(clear[name]):>10}{np.median(clear[name]):>10.0f}"
            f"{100 * np.mean(hidden[name]):>8.0f}%{min(wrist[name], default=0):>9}{len(times):>9}"
            f"{max(times, default=0):>9.1f}"
        )
    everything = [value for values in hidden.values() for value in values]
    targets = [value for values in unseen.values() for value in values]
    smallest = min(clear, key=lambda name: min(clear[name]))
    print(f"\nsmallest object   {smallest}, {min(clear[smallest])} pixels in the overhead image")
    print(f"hidden at start   {sum(everything)}/{len(everything)} objects in the overhead image, by the arm or others")
    print(f"fetched object    hidden from both cameras at the start in {sum(t > 0 for t in targets)}/{len(targets)}")
    print(f"never seen        {sum(np.isinf(t) for t in targets)}/{len(targets)} before the lift")
    print(f"rendering         {np.median([r['render_ms'] for r in results]):.0f} ms for both images")
    print(f"lifted            {sum(r['lifted'] for r in results)}/{len(results)}")


def main():
    parser = argparse.ArgumentParser(description="Camera checks")
    parser.add_argument("--count", type=int, default=60, help="scenes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=4, help="processes; each needs graphics memory")
    args = parser.parse_args()
    started = time.monotonic()
    with ProcessPoolExecutor(args.jobs) as pool:
        report(list(pool.map(check_scene, [(args.seed, i) for i in range(args.count)])))
    print(f"images saved to {OUTPUT_DIR}\nfinished in {time.monotonic() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
