"""Render the demo video without a window, from scenes that were recorded in a test.

Nothing is simulated again: the motion, the sentence and the command it was read as all come from the third language
test, and the numbers at the end from the saved results. The picture says how fast a scene is played and that the
scenes were picked. Needs the extras `plot`, `train` and `video`.
Run from any folder:
python scripts/make_video.py [--out outputs/video/rivet_demo.mp4] [--sheet outputs/video/sheet.png]
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check_tasks import load_config
from record_dataset import REPOSITORY
from rivet.envs.bench_env import SCENE
from rivet.envs.observation import Observer
from rivet.policy.results import ResultsPage
from rivet.sim import Robot
from rivet.tasks import TASKS

TEST = REPOSITORY / "outputs" / "instruction_test" / "third_test"
FPS = 30
FRAME_S = 0.016  # between two recorded positions
IMAGE_S = 0.1  # the policy gets a new image this often
SIZE = (1280, 720)
VIEW = (944, 600)
SIDE = 312  # width of the camera images
MARGIN = 12
DARK, PANEL, LIGHT, SOFT = (22, 22, 28), (38, 38, 47), (245, 245, 248), (172, 172, 186)
ACCENT, GOOD, BAD = (164, 140, 255), (110, 214, 150), (255, 138, 118)
TYPE_S, READ_S, END_S = 1.3, 1.2, 1.6  # a sentence is typed, its command is shown, and the end stands still
LETTERS_PER_S = 40


@dataclass(frozen=True)
class Clip:
    """A recorded scene, the speed it is played at, and what is written at its end."""

    task: str
    seed: int
    speed: int
    end: str
    success: bool = True


CLIPS = (
    Clip("fetch", 3080005, 1, "Solved"),
    Clip("sort", 3080015, 2, "Solved"),
    Clip("tidy", 3080018, 4, "Solved"),
)
FAILURE = Clip("sort", 3080004, 2, "Failed: the screw it carried knocked over the glass", success=False)
REFUSED = "Pour the liquid from the glass vial into the drinking glass."
REFUSED_S = 3.5
TITLE_S, RESULTS_S = 5.0, 10.0


def font(size):
    return ImageFont.load_default(size)


def command_text(told):
    """`sort nut right_bin` as `sort · nut · right bin`."""
    return " · ".join(part.replace("hand_over", "hand-over").replace("_", " ") for part in told.split())


def recorded_index(time_s, speed, count):
    """Which recorded position the video shows `time_s` after the motion began."""
    return min(round(time_s * speed / FRAME_S), count - 1)


class Stage:
    """Draws one recorded scene with its camera images and the text below."""

    def __init__(self, clip, view=VIEW):
        path = TEST / "scenes" / f"sentence_{clip.task}_{clip.seed}.npz"
        with np.load(path) as file:
            self.frames, about = file["frames"], json.loads(str(file["about"]))
        self.row = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if self.row["success"] != clip.success:
            raise ValueError(f"{path.name} did not end as the video says")
        self._robot = Robot(SCENE, about["kinds"])
        self._renderer = mujoco.Renderer(self._robot.model, view[1], view[0])
        self._observer = Observer(self._robot, load_config("observation"))
        self._shown, self._images = None, {}
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0.0, 0.25, 0.14]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.3, -90, -33

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._renderer.close()
        self._observer.close()

    def view(self, index):
        self._robot.data.qpos[:] = self.frames[index]
        mujoco.mj_forward(self._robot.model, self._robot.data)
        self._renderer.update_scene(self._robot.data, self.camera)
        return Image.fromarray(self._renderer.render())

    def picture(self, index, sentence, command="", speed=1, end="", good=True, source=""):
        """The whole picture at one recorded position."""
        sheet = Image.new("RGB", SIZE, DARK)
        sheet.paste(self.view(index), (0, 0))
        moment = int(index * FRAME_S / IMAGE_S + 1e-6)
        if moment != self._shown:
            # Like the policy, this sees the bench only ten times a second.
            self._robot.data.qpos[:] = self.frames[min(round(moment * IMAGE_S / FRAME_S), len(self.frames) - 1)]
            mujoco.mj_forward(self._robot.model, self._robot.data)
            self._images, self._shown = self._observer.images(), moment
        draw, left, top = ImageDraw.Draw(sheet), VIEW[0] + MARGIN, MARGIN
        for name, text in (("overhead_cam", "Overhead camera"), ("wrist_cam", "Wrist camera")):
            image = Image.fromarray(self._images[name])
            height = round(SIDE * image.height / image.width)
            draw.text((left, top), text, SOFT, font(16))
            sheet.paste(image.resize((SIDE, height), Image.Resampling.NEAREST), (left, top + 24))
            top += height + 24 + MARGIN
        if speed != 1:
            self._tag(draw, (MARGIN, MARGIN), f"{speed}x speed", LIGHT)
        if end:
            self._tag(draw, (MARGIN, VIEW[1] - 50), end, GOOD if good else BAD)
        draw.text((24, VIEW[1] + 18), "> " + sentence, LIGHT, font(26))
        if command:
            draw.text((24, VIEW[1] + 62), command, ACCENT if good else BAD, font(22))
        draw.text((SIZE[0] - 20, SIZE[1] - 14), source, SOFT, font(14), anchor="rs")
        return sheet

    @staticmethod
    def _tag(draw, corner, text, color):
        box = draw.textbbox(corner, text, font(22))
        draw.rounded_rectangle((box[0] - 2, box[1] - 8, box[2] + 22, box[3] + 10), 8, PANEL)
        draw.text((corner[0] + 10, corner[1]), text, color, font(22))


def typed(sentence, time_s):
    """The part of a sentence that is typed by now."""
    return sentence[: int(time_s * max(LETTERS_PER_S, len(sentence) / TYPE_S))]


def title(picture_s=TITLE_S):
    """The robot from all sides, with the name of the project."""
    text_width = 400
    with Stage(CLIPS[-1], (SIZE[0] - text_width, SIZE[1])) as stage:
        for number in range(round(picture_s * FPS)):
            share = number / (picture_s * FPS)
            stage.camera.azimuth, stage.camera.elevation = -140 + 50 * share, -24
            stage.camera.distance = 1.55
            sheet = Image.new("RGB", SIZE, DARK)
            sheet.paste(stage.view(0), (text_width, 0))
            draw = ImageDraw.Draw(sheet)
            draw.text((40, 150), "RIVET", LIGHT, font(76))
            draw.multiline_text(
                (42, 262), "A simulated workbench\nassistant that follows\nEnglish instructions", SOFT, font(27),
                spacing=10,
            )
            draw.multiline_text(
                (42, 420), "7-joint arm, three fingers\nLearned from camera images\nEverything is simulation", SOFT,
                font(20), spacing=9,
            )
            draw.multiline_text(
                (42, SIZE[1] - 90), "Scenes picked from a test\nof 300 runs with sentences", SOFT, font(18), spacing=7
            )
            yield sheet


def play(clip):
    """One scene: the sentence is typed and read, then the robot moves."""
    with Stage(clip) as stage:
        sentence, count = stage.row["sentence"], len(stage.frames)
        command = "Read as:  " + command_text(stage.row["told"])
        source = f"picked test scene, seed {clip.seed}"
        for number in range(round((TYPE_S + READ_S) * FPS)):
            time_s = number / FPS
            yield stage.picture(0, typed(sentence, time_s), command if time_s >= TYPE_S else "", source=source)
        motion_s = (count - 1) * FRAME_S / clip.speed
        for number in range(round(motion_s * FPS)):
            index = recorded_index(number / FPS, clip.speed, count)
            yield stage.picture(index, sentence, command, clip.speed, source=source)
        last = stage.picture(count - 1, sentence, command, clip.speed, clip.end, clip.success, source)
        for _ in range(round((END_S if clip.success else 2 * END_S) * FPS)):
            yield last


def refuse():
    """A sentence that the reader refused in the test. The robot does not move."""
    with (TEST / "reading.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["method"] == "reader" and row["sentence"] == REFUSED]
    if [row["read"] for row in rows] != ["refuse"]:
        raise ValueError("the reader did not refuse this sentence in the test")
    with Stage(next(clip for clip in CLIPS if clip.task == "tidy")) as stage:
        for number in range(round((TYPE_S + REFUSED_S) * FPS)):
            time_s = number / FPS
            text = "Refused: the robot can only fetch, sort and tidy" if time_s >= TYPE_S else ""
            yield stage.picture(0, typed(REFUSED, time_s), text, good=False, source="picked test sentence")


def results():
    """The numbers of the saved tests, including what was missed."""
    page = ResultsPage(REPOSITORY)
    sheet = Image.new("RGB", SIZE, DARK)
    draw = ImageDraw.Draw(sheet)
    draw.text((60, 40), "Results", LIGHT, font(46))
    draw.text((60, 104), "Scenes solved, 100 new scenes per task and column", SOFT, font(20))
    columns = (60, 330, 640, 950)
    header = ("", "Policy, right command given", "Policy, typed sentence", "Classical controller")
    for left, text in zip(columns, header):
        draw.text((left, 156), text, SOFT, font(20))
    final, third = page.final["methods"], page.language[-1]
    for number, task in enumerate(TASKS):
        top = 196 + 62 * number
        draw.line((60, top - 6, SIZE[0] - 60, top - 6), PANEL, 2)
        counts = (final["policy"][task], third["scenes"]["sentence"][task], final["controller"][task])
        draw.text((columns[0], top + 6), task.capitalize(), LIGHT, font(30))
        for left, result in zip(columns[1:], counts):
            draw.text((left, top + 6), str(result["solved"]), LIGHT, font(34))
    read, new = third["reading"]["reader"], page.new["methods"]["policy"]
    asked = np.sum([read[f"outside, {task}"] for task in TASKS], axis=0)
    refused = read["outside, refuse"]
    check, met = next(item for item in third["checks"].items() if item[0].startswith("outside refused"))
    verdict = f"limit {'met' if met else 'missed'}: {check.split(', ')[1]}"
    objects = ", ".join(f"{kind.replace('_', ' ')} {r['solved']} of {r['scenes']}" for kind, r in new.items())
    lines = [
        f"Sentences by another AI: {asked[0]} of {asked[1]} commands read right",
        f"Sentences to refuse: {refused[0]} of {refused[1]} refused, {verdict}",
        f"Objects it never learned: {objects}",
        "The controller reads exact object poses. The policy gets camera images, its joints and the command.",
        "Recorded poses were labels in training. Everything is simulation, nothing ran on real hardware.",
    ]
    for number, line in enumerate(lines):
        draw.text((60, 412 + 40 * number), line, LIGHT if number < 3 else SOFT, font(22))
    draw.text((60, SIZE[1] - 56), "github.com/luminolous/RIVET", ACCENT, font(24))
    for _ in range(round(RESULTS_S * FPS)):
        yield sheet


def pictures():
    """All pictures of the video in order, with the name of their part."""
    yield from (("title", image) for image in title())
    for clip in CLIPS:
        yield from ((clip.task, image) for image in play(clip))
    yield from (("refused", image) for image in refuse())
    yield from (("failure", image) for image in play(FAILURE))
    yield from (("results", image) for image in results())


def save_sheet(path, kept):
    """Small copies of some pictures, to check the video without playing it."""
    width, height, columns = 640, 360, 3
    sheet = Image.new("RGB", (columns * width, -(-len(kept) // columns) * height))
    for number, image in enumerate(kept):
        sheet.paste(image.resize((width, height)), (number % columns * width, number // columns * height))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description="Render the demo video")
    parser.add_argument("--out", type=Path, default=REPOSITORY / "outputs" / "video" / "rivet_demo.mp4")
    parser.add_argument("--sheet", type=Path, help="also save an overview of pictures every 5 s")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(args.out), SIZE, fps=FPS, codec="libx264", quality=8)
    writer.send(None)
    count, kept, begins = 0, [], {}
    for part, image in pictures():
        begins.setdefault(part, count / FPS)
        if args.sheet and count % (5 * FPS) == 4 * FPS:
            kept.append(image)
        writer.send(np.asarray(image).tobytes())
        count += 1
    writer.close()
    if args.sheet:
        save_sheet(args.sheet, kept)
    for part, time_s in begins.items():
        print(f"{time_s:5.1f} s  {part}")
    print(f"wrote {args.out}: {count / FPS:.1f} s, {args.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
