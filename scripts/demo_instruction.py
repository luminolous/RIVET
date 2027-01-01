"""Give the robot instructions in English and watch it carry them out.

A sentence is read into a command first. The policy gets this command, the camera images and the robot state, but
not the sentence. Sentences that are unclear or ask for something impossible are refused.
Run from any folder:
python scripts/demo_instruction.py [--seed 0] [--objects some|all] [--no-cameras]
python scripts/demo_instruction.py --headless --say "Hand me the pliers." "Tidy up."
python scripts/demo_instruction.py --record docs/images/instructions.gif --speed 4 --say "Hand me the pliers."
The sentences are typed in the terminal. Other inputs: `reset` puts everything back to where it was at the beginning,
`new` brings other objects, `quit` ends, and Ctrl+C stops a motion.
The scene goes on from one sentence to the next. After each command, a fixed motion that is not part of the policy
brings the arm back to its start. What was fetched stays in the hand-over zone until something else is fetched; then
the user takes it. After a failure or a stop, the scene starts again from the beginning.
The bottom left of the window shows what the cameras of the robot see.
--record saves everything as a GIF without a window, with each sentence below the picture.
"""

import argparse
import queue
import sys
import threading
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from evaluate_policy import prepare  # first, because it limits the threads of the libraries
from check_tasks import load_config
from demo_policy import lay_out, make_room
from demo_tasks import CLIP_FRAME_S, ClipRecorder
from demo_trajectory import STEPS_PER_FRAME, open_viewer
from record_dataset import REPOSITORY
from rivet.envs import BenchEnv
from rivet.envs.bench_env import SCENE
from rivet.grasping import Stopped
from rivet.language.reader import load_reader
from rivet.policy.evaluation import go_on
from rivet.sim import Robot
from rivet.tasks import MODES, CannotDo, Session, read_poses
from train_policy import RUNS

READER = RUNS / "reader" / "reader.pt"
POLICY_THREADS = 4
READ_S = 1.5  # a clip stands still this long, so that one can read each sentence
LEAD_S = 0.4  # the window shows the motion this much later than it is computed


class LiveView:
    """Plays the motion in a window at real speed while it is computed.

    The policy needs a moment between two steps. The window runs a little behind, so that these pauses do not show.
    If the computer cannot keep up, the motion becomes slower but never jumps.
    """

    def __init__(self, kinds, viewer_for=open_viewer):
        self._robot = Robot(SCENE, kinds)  # only for display; the simulation has its own
        self.frame_s = STEPS_PER_FRAME * self._robot.model.opt.timestep
        self._lead = round(LEAD_S / self.frame_s)
        self._frames = queue.Queue(2 * self._lead)
        self._viewer = viewer_for(self._robot)
        self._has_room = False
        self.waits = 0
        """How often the motion had to wait for the computation."""

    def is_open(self):
        return self._viewer.is_running()

    def close(self):
        self._viewer.close()

    def show_text(self, text):
        # MuJoCo 4.2.0 draws images behind the scene unless there is a text as well.
        self._viewer.set_texts((None, None, text, ""))

    def add(self, positions, images=None):
        """Give the next frame. Waits while the window is too far behind."""
        while True:
            if not self.is_open():
                raise Stopped
            try:
                return self._frames.put((positions, images), timeout=0.1)
            except queue.Full:
                pass

    def show(self, positions, images=None):
        self._robot.data.qpos[:] = positions
        mujoco.mj_forward(self._robot.model, self._robot.data)
        window = self._viewer.viewport
        if images and window is not None and window.height > 0:
            if not self._has_room:
                with self._viewer.lock():
                    make_room(self._viewer.cam)
                self._has_room = True
            self._viewer.set_images(lay_out(images, window))
        self._viewer.sync()

    def __enter__(self):
        """Begin to play what is added from now on."""
        self._frames = queue.Queue(2 * self._lead)
        self._is_complete, self._is_cancelled = threading.Event(), threading.Event()
        self._player = threading.Thread(target=self._play, daemon=True)
        self._player.start()
        return self

    def __exit__(self, error, *_):
        """Wait until everything is shown, or stop at once after an error."""
        (self._is_complete if error is None else self._is_cancelled).set()
        self._player.join()

    def _play(self):
        start, number, buffering = 0.0, 0, True
        while self.is_open() and not self._is_cancelled.is_set():
            if buffering:
                if self._frames.qsize() < self._lead and not self._is_complete.is_set():
                    time.sleep(self.frame_s)
                    continue
                start, number, buffering = time.perf_counter(), 0, False
            try:
                frame = self._frames.get_nowait()
            except queue.Empty:
                if self._is_complete.is_set():
                    return
                buffering, self.waits = True, self.waits + 1
                continue
            self.show(*frame)
            number += 1
            time.sleep(max(0.0, start + number * self.frame_s - time.perf_counter()))


class ClipView:
    """Stands in for `LiveView` and takes pictures instead of opening a window."""

    def __init__(self, kinds, speed):
        self._robot = Robot(SCENE, kinds)
        self._clip = ClipRecorder(self._robot, speed)
        self._text = ""

    def is_open(self):
        return True

    def close(self):
        pass

    def save(self, path):
        self._clip.save(path)

    def show_text(self, text):
        self._text = text

    def show(self, positions, images=None):
        """Stand still for a moment."""
        self.add(positions)
        if self._clip.frames:
            self._clip.frames += [self._with_text(self._picture)] * round(READ_S / CLIP_FRAME_S)

    def add(self, positions, images=None):
        self._robot.data.qpos[:] = positions
        mujoco.mj_forward(self._robot.model, self._robot.data)
        count = len(self._clip.frames)
        for _ in range(STEPS_PER_FRAME):
            self._clip.update()
        if len(self._clip.frames) > count:
            self._picture = self._clip.frames[-1]
            self._clip.frames[count:] = [self._with_text(self._picture)]

    def _with_text(self, picture):
        height, width = picture.shape[:2]
        image = Image.new("RGB", (width, height + 52), (30, 30, 36))
        image.paste(Image.fromarray(picture))
        first, _, second = self._text.partition("\n")
        draw = ImageDraw.Draw(image)
        draw.text((14, height + 5), first, font=ImageFont.load_default(18), fill=(255, 255, 255))
        draw.text((14, height + 29), second, font=ImageFont.load_default(14), fill=(190, 170, 240))
        return np.asarray(image)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class LiveEnv(BenchEnv):
    """Sends its motion and camera images to `view`, if there is one."""

    view = None
    with_cameras = True

    def reset(self, **kwargs):
        self._count, self._images = 0, None
        self.on_step = None
        result = super().reset(**kwargs)
        self.on_step = self._send
        return result

    def observe(self):
        observation = super().observe()
        if self.with_cameras:
            self._images = {name: values for name, values in observation.items() if values.ndim == 3}
        return observation

    def camera_images(self):
        """The newest images, once. None if they are not shown or were asked for before."""
        images, self._images = self._images, None
        return images

    def _send(self):
        self._count += 1
        if self.view is not None and self._count % STEPS_PER_FRAME == 0:
            self.view.add(self.robot.data.qpos.copy(), self.camera_images())


def in_words(command):
    """A command as English words, such as `sort: pcb to left bin`."""
    if command.kind is None:
        return "tidy everything"
    kind = command.kind.replace("_", " ")
    return f"{command.task}: {kind}" + (f" to {command.place}".replace("_", " ") if command.place else "")


class Demo:
    """One scene in which command follows command."""

    def __init__(self, env, policy, reader, view_for=None):
        """`view_for` makes the view from the kinds of the objects. Without it, nothing is shown."""
        self._env, self._policy, self._reader, self._view_for = env, policy, reader, view_for

    def begin(self, scene, new_window=True):
        """Put the objects of a scene where they start."""
        self._env.reset(options={"scene": scene})
        self._scene = scene
        self._session = Session(self._env.layout, scene.kinds)
        self._policy.start("tidy", None, None)  # forgets the slots of the scene before
        if self._view_for and new_window:
            if self._env.view is not None:
                self._env.view.close()
            self._env.view = self._view_for(scene.kinds)
        self._show("Type an instruction in the terminal.")

    def restart(self):
        self.begin(self._scene, new_window=False)

    def _show(self, text):
        view = self._env.view
        if view is not None:
            view.show_text(text)
            view.show(self._env.robot.data.qpos.copy(), self._env.camera_images())

    def follow(self, text):
        """Read one sentence and carry it out. Returns the result row, or None if nothing was done."""
        started = time.perf_counter()
        reading = self._reader.read([text])[0]
        took_ms = 1000 * (time.perf_counter() - started)
        command = reading.command
        if command is None:
            guess = f"; closest: {in_words(reading.best)}, {reading.confidence:.0%} sure" if reading.best else ""
            print(f"  refused: this is no clear task for me{guess}", flush=True)
            self._show(f"{text}\nrefused: no clear task for me")
            return None
        print(f"  understood: {in_words(command)} ({reading.confidence:.0%} sure, {took_ms:.0f} ms)", flush=True)
        env = self._env
        try:
            positions = {name: pose[0] for name, pose in read_poses(env.robot).items()}
            kinds, moves = self._session.prepare(command, positions)
        except CannotDo as problem:
            print(f"  not possible: {problem}", flush=True)
            return None
        for name, (x, y, yaw) in moves.items():
            print(f"  you take the {self._scene.kinds[name].replace('_', ' ')} from the hand-over zone", flush=True)
            env.robot.set_object_pose(name, [x, y, 0.0], yaw)
        self._show(f"{text}\n{in_words(command)}")
        try:
            with env.view or nullcontext():
                row = go_on(env, self._policy, command, kinds)
                if row["success"]:
                    env.return_to_ready()
        except (KeyboardInterrupt, Stopped):
            print("  stopped", flush=True)
            row = None
        else:
            end = "done" if row["success"] else f"FAILED, {row['cause']} ({row['details']})"
            print(f"  {end} after {row['steps'] * env.period_s:.0f} s", flush=True)
        if (row is None or not row["success"]) and (env.view is None or env.view.is_open()):
            print("  everything goes back to where it was at the beginning", flush=True)
            self.restart()
        return row


def draw_scene(env, seed, mode):
    """Random objects that suit all three tasks: the hand-over zone is free."""
    env.reset(seed=seed, options={"task": "fetch", "mode": mode})
    kinds = list(env.scene.kinds.values())
    names = []
    for kind in dict.fromkeys(kinds):
        count = kinds.count(kind)
        names.append(kind.replace("_", " ") + (f" x{count}" if count > 1 else ""))
    print(f"\nscene {seed}, on the bench: {', '.join(names)}", flush=True)
    return env.scene


def main():
    parser = argparse.ArgumentParser(description="Give the robot instructions in English")
    parser.add_argument("--seed", type=int, default=0, help="first scene; `new` goes on to the next one")
    parser.add_argument("--objects", choices=MODES, default="some", help="3 to 5 objects, or one of each kind")
    parser.add_argument("--no-cameras", action="store_true", help="do not show what the robot's cameras see")
    parser.add_argument("--say", nargs="+", metavar="SENTENCE", help="carry these out instead of asking")
    parser.add_argument("--headless", action="store_true", help="open no window; needs --say")
    parser.add_argument("--record", type=Path, metavar="FILE", help="save a GIF instead; needs --say")
    parser.add_argument("--speed", type=int, default=1, help="how much faster a GIF runs than real time")
    args = parser.parse_args()
    if args.headless and not args.say:
        parser.error("--headless needs --say")
    if args.record and (not args.say or args.headless or args.speed < 1):
        parser.error("--record needs --say, a --speed of at least 1 and no --headless")
    if not 0 <= args.seed < load_config("dataset")["splits"]["validation"]["first_seed"]:
        parser.error("the seed is reserved for the evaluation; use a small number")
    final = load_config("final_test")
    checkpoint = RUNS / final["run"] / "checkpoints" / f"step_{final['step']:06d}.pt"
    if not READER.exists() or not checkpoint.exists():
        parser.error("no trained weights yet; run scripts/download_weights.py first")
    env, policy = prepare(checkpoint, load_config(final["config"])["execution"], LiveEnv)
    torch.set_num_threads(POLICY_THREADS)
    env.with_cameras = not args.no_cameras
    reader = load_reader(READER, load_config("reader"), REPOSITORY, env.layout)

    if args.record:
        view_for = partial(ClipView, speed=args.speed)
    else:
        view_for = None if args.headless else LiveView
    demo = Demo(env, policy, reader, view_for)
    waiting, seed = list(args.say or []), args.seed
    try:
        demo.begin(draw_scene(env, seed, args.objects))
        while True:
            if waiting:
                text = waiting.pop(0)
                print(f"> {text}", flush=True)
            elif args.say:
                break
            else:
                text = input("> ").strip()
            if text.lower() in ("quit", "exit"):
                break
            if env.view is not None and not env.view.is_open():
                print("The window was closed.")
                break
            if text.lower() == "new":
                seed += 1
                demo.begin(draw_scene(env, seed, args.objects))
            elif text.lower() == "reset":
                demo.restart()
            elif text:
                demo.follow(text)
        if args.record:
            env.view.save(args.record)
            print(f"saved {args.record}")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if env.view is not None:
            env.view.close()
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
