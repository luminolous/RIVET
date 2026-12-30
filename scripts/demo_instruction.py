"""Give the robot instructions in English and watch it carry them out.

A sentence is read into a command first. The policy gets this command, the camera images and the robot state, but
not the sentence. Sentences that are unclear or ask for something impossible are refused.
Run from any folder:
python scripts/demo_instruction.py [--seed 0] [--objects some|all] [--no-cameras]
python scripts/demo_instruction.py --headless --say "Hand me the pliers." "Tidy up."
The sentences are typed in the terminal. Other inputs: `new` for other objects, `quit` to end, Ctrl+C to stop a motion.
Every sentence begins with the same objects at the same places, because the policy learned to start like this.
The bottom left of the window shows what the cameras of the robot see.
"""

import argparse
import queue
import sys
import threading
import time
from dataclasses import replace

import mujoco
import torch

from evaluate_policy import prepare  # first, because it limits the threads of the libraries
from check_tasks import load_config
from demo_policy import lay_out, make_room
from demo_trajectory import STEPS_PER_FRAME, open_viewer
from record_dataset import REPOSITORY
from rivet.envs import BenchEnv
from rivet.envs.bench_env import SCENE
from rivet.grasping import Stopped
from rivet.language.reader import load_reader
from rivet.policy.evaluation import run_scene
from rivet.sim import Robot
from rivet.tasks import MODES
from train_policy import RUNS

READER = RUNS / "reader" / "reader.pt"
POLICY_THREADS = 4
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
        return command.task
    return f"{command.task}: {command.kind} to {command.place}".replace("_", " ")


def why_not(command, kinds):
    """Why a command cannot be carried out in a scene with these objects, or an empty text."""
    count = list(kinds.values()).count(command.kind)
    if command.kind is None or count == 1 or count > 1 and command.task == "sort":
        return ""
    name = command.kind.replace("_", " ")
    if count == 0:
        return f"no {name} on the bench"
    return f"more than one {name} on the bench, and I fetch only a single one"


def follow(text, reader, env, policy, scene, seed):
    """Read one sentence and carry it out. Returns the result row, or None if nothing was done."""
    started = time.perf_counter()
    reading = reader.read([text])[0]
    took_ms = 1000 * (time.perf_counter() - started)
    if reading.command is None:
        guess = f"; closest: {in_words(reading.best)}, {reading.confidence:.0%} sure" if reading.best else ""
        print(f"  refused: this is no clear task for me{guess}", flush=True)
        return None
    print(f"  understood: {in_words(reading.command)} ({reading.confidence:.0%} sure, {took_ms:.0f} ms)", flush=True)
    problem = why_not(reading.command, scene.kinds)
    if problem:
        print(f"  not possible: {problem}", flush=True)
        return None
    scene = replace(scene, command=reading.command)

    def run():
        return run_scene(env, policy, seed, scene.command.task, scene=scene)["row"]

    if env.view is None:
        row = run()
    else:
        env.view.show_text(f"{text}\n{in_words(reading.command)}")
        with env.view:
            row = run()
    end = "done" if row["success"] else f"FAILED, {row['cause']} ({row['details']})"
    print(f"  {end} after {row['steps'] * env.period_s:.0f} s", flush=True)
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
    args = parser.parse_args()
    if args.headless and not args.say:
        parser.error("--headless needs --say")
    if not 0 <= args.seed < load_config("dataset")["splits"]["validation"]["first_seed"]:
        parser.error("the seed is reserved for the evaluation; use a small number")
    if not READER.exists():
        parser.error("no reader yet; run scripts/train_reader.py first")
    final = load_config("final_test")
    path = RUNS / final["run"] / "checkpoints" / f"step_{final['step']:06d}.pt"
    env, policy = prepare(path, load_config(final["config"])["execution"], LiveEnv)
    torch.set_num_threads(POLICY_THREADS)
    env.with_cameras = not args.no_cameras
    reader = load_reader(READER, load_config("reader"), REPOSITORY, env.layout)

    waiting, seed, scene = list(args.say or []), args.seed, None
    try:
        while True:
            if scene is None:
                scene = draw_scene(env, seed, args.objects)
                if env.view is not None:
                    env.view.close()
                if not args.headless:
                    env.view = LiveView(scene.kinds)
                    env.view.show_text("Type an instruction in the terminal.")
                    env.view.show(env.robot.data.qpos.copy(), env.camera_images())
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
                seed, scene = seed + 1, None
            elif text:
                try:
                    follow(text, reader, env, policy, scene, seed)
                except (KeyboardInterrupt, Stopped):
                    print("  stopped", flush=True)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if env.view is not None:
            env.view.close()
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
