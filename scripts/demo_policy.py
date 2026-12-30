"""Show how a trained policy solves scenes, at real speed and exactly as they were judged.

Long scenes do not always end the same way twice. So each scene is first run without a window and its motion
is saved; the window then plays that recording. Recordings are in `outputs/runs/<run>/demos/`.
Run from any folder:
python scripts/demo_policy.py --run NAME [--only success|failure] [--scenes tidy:2050104 ...] [--speed 1]
python scripts/demo_policy.py --run NAME --record --scenes tidy:2050104 ... [--jobs 5]
Without --scenes, all recordings are played. Closing the window goes on to the next scene.
The bottom left shows what the cameras of the robot see, in the size and at the rate the policy gets it.
--no-cameras leaves these pictures out. They need Pillow, which comes with the `plot` extra.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_policy import prepare  # first, because it limits the threads of the libraries
from check_tasks import load_config
from demo_trajectory import STEPS_PER_FRAME, open_viewer
from rivet.envs import BenchEnv
from rivet.envs.bench_env import SCENE
from rivet.envs.observation import Observer
from rivet.policy.evaluation import run_scene
from rivet.sim import Robot
from rivet.tasks import TASKS
from train_policy import RUNS

START_PAUSE_S = 1.5
END_PAUSE_S = 2.5
FRAMES_PER_IMAGE = 6  # about 10 images per second, like the policy
PANEL_SHARE = 0.27  # height of the camera images in the window
PANEL_GAP = 10  # pixels


class RecordingEnv(BenchEnv):
    """Keeps the whole motion of a scene, and when each collision began."""

    def reset(self, **kwargs):
        self.frames, self.events, self._count = [], [], 0
        self.on_step = self._keep
        result = super().reset(**kwargs)
        self.frames.append(self.robot.data.qpos.copy())
        return result

    def step(self, action):
        result = super().step(action)
        known = {text for _, text in self.events}
        time_s = self._count * self.robot.model.opt.timestep
        self.events += [(time_s, pair) for pair in result[-1]["collisions"] if pair not in known]
        return result

    def _keep(self):
        self._count += 1
        if self._count % STEPS_PER_FRAME == 0:
            self.frames.append(self.robot.data.qpos.copy())


def read_scene(text):
    """`tidy:2050104` as task and seed."""
    task, _, seed = text.partition(":")
    if task not in TASKS or not seed.isdigit():
        raise argparse.ArgumentTypeError(f"expected task:seed, got {text!r}")
    return task, int(seed)


def record(job):
    """Run one scene without a window and save it. Returns its result row."""
    path, config_name, (task, seed), folder = job
    env, policy = prepare(path, load_config(config_name)["execution"], RecordingEnv)
    row = run_scene(env, policy, seed, task)["row"]
    about = {"row": row, "kinds": dict(env.scene.kinds), "events": env.events, "checkpoint": path.stem}
    np.savez_compressed(folder / f"{task}_{seed}.npz", frames=np.stack(env.frames), about=json.dumps(about))
    env.close()
    return row


def command_of(row):
    return " ".join(word for word in (row["task"], row["kind"], row["place"]) if word)


def describe(row):
    end = "success" if row["success"] else f"FAILURE, {row['cause']} ({row['details']})"
    return f"{command_of(row)}, seed {row['seed']}, {row['objects']} objects: {end}"


def draw_images(robot, frames):
    """What each camera of the robot sees during a recording, as lists of images by camera name."""
    images = {}
    with Observer(robot, load_config("observation")) as observer:
        for frame in frames[::FRAMES_PER_IMAGE]:
            robot.data.qpos[:] = frame
            mujoco.mj_forward(robot.model, robot.data)
            for name, image in observer.images().items():
                images.setdefault(name, []).append(image)
    return images


def lay_out(images, window):
    """Named images side by side in the bottom left of a window, as `Handle.set_images` takes them."""
    height = round(PANEL_SHARE * window.height)
    title = max(12, height // 10)
    font = ImageFont.load_default(title)
    left, panels = window.left + PANEL_GAP, []
    for name, image in images.items():
        width = round(height * image.shape[1] / image.shape[0])
        panel = Image.new("RGB", (width, height + title + 6), (30, 30, 36))
        panel.paste(Image.fromarray(image).resize((width, height), Image.Resampling.NEAREST), (0, title + 6))
        ImageDraw.Draw(panel).text((6, 1), name, font=font, fill=(255, 255, 255))
        panels.append((mujoco.MjrRect(left, window.bottom + PANEL_GAP, *panel.size), np.asarray(panel)))
        left += width + PANEL_GAP
    return panels


def make_room(camera):
    """Move the view so that the bench stands above the camera images."""
    camera.lookat[2] -= 0.12
    camera.distance *= 1.1


def play(path, speed, with_cameras=True):
    """Show one recording in a window. Returns early if the window is closed."""
    with np.load(path) as file:
        frames, about = file["frames"], json.loads(str(file["about"]))
    robot = Robot(SCENE, about["kinds"])
    frame_s = STEPS_PER_FRAME * robot.model.opt.timestep
    print(f"{describe(about['row'])}, {len(frames) * frame_s:.0f} s", flush=True)
    events = list(about["events"])
    images = draw_images(robot, frames) if with_cameras else {}

    def show(number):
        robot.data.qpos[:] = frames[number]
        mujoco.mj_forward(robot.model, robot.data)
        window = viewer.viewport
        if images and number % FRAMES_PER_IMAGE == 0 and window is not None and window.height > 0:
            present = {name: series[number // FRAMES_PER_IMAGE] for name, series in images.items()}
            viewer.set_images(lay_out(present, window))
        viewer.sync()

    viewer = open_viewer(robot)
    # MuJoCo 4.2.0 draws images behind the scene, where nobody sees them, unless there is a text as well.
    viewer.set_texts((None, None, command_of(about["row"]), f"seed {about['row']['seed']}"))
    try:
        if images:
            with viewer.lock():
                make_room(viewer.cam)
        show(0)
        time.sleep(START_PAUSE_S)
        start = time.perf_counter()
        for number in range(len(frames)):
            if not viewer.is_running():
                return
            while events and events[0][0] <= number * frame_s:
                print("    {:.1f} s: collision, {}".format(*events.pop(0)), flush=True)
            show(number)
            time.sleep(max(0.0, number * frame_s / speed - (time.perf_counter() - start)))
        for event in events:
            print("    {:.1f} s: collision, {}".format(*event), flush=True)
        time.sleep(END_PAUSE_S)
    finally:
        viewer.close()


def main():
    parser = argparse.ArgumentParser(description="Show scenes that a policy solved or failed")
    parser.add_argument("--run", required=True, help="folder in outputs/runs/")
    parser.add_argument("--scenes", type=read_scene, nargs="+", metavar="TASK:SEED")
    parser.add_argument("--only", choices=("success", "failure"), help="play only scenes that ended like this")
    parser.add_argument("--speed", type=float, default=1.0, help="how much faster than real to play")
    parser.add_argument("--no-cameras", action="store_true", help="do not show what the robot's cameras see")
    parser.add_argument("--record", action="store_true", help="run the scenes and save them; opens no window")
    parser.add_argument("--config", default="policy_images", help="file in configs/ with the execution settings")
    parser.add_argument("--jobs", type=int, default=5, help="processes; each needs about 1 GB of memory")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be above 0")
    folder = RUNS / args.run / "demos"
    if args.record:
        if not args.scenes:
            parser.error("--record needs --scenes")
        test = load_config("dataset")["splits"]["test"]["first_seed"]
        if any(seed >= test for _, seed in args.scenes):
            parser.error("test seeds are only for the final test")
        folder.mkdir(exist_ok=True)
        checkpoint = max((RUNS / args.run / "checkpoints").glob("step_*.pt"))
        with ProcessPoolExecutor(args.jobs) as pool:
            for row in pool.map(record, [(checkpoint, args.config, scene, folder) for scene in args.scenes]):
                print(describe(row), flush=True)
        return 0

    paths = [folder / f"{task}_{seed}.npz" for task, seed in args.scenes or []] or sorted(folder.glob("*.npz"))
    missing = [path.stem for path in paths if not path.exists()]
    if missing or not paths:
        parser.error(f"not recorded yet: {', '.join(missing) or 'no scenes'}; use --record first")
    for path in paths:
        with np.load(path) as file:
            success = json.loads(str(file["about"]))["row"]["success"]
        if args.only is None or success == (args.only == "success"):
            play(path, args.speed, not args.no_cameras)
    return 0


if __name__ == "__main__":
    sys.exit(main())
