"""Render the demo video without a window, from scenes that were recorded in a test.

Nothing is simulated again: the motion, the sentence and the command it was read as all come from the third language
test, and the numbers at the end from the saved results. The picture says how fast a scene is played and that the
scenes were picked. The large view has a darker room than the simulation; the two camera images are the unchanged ones
that the policy gets. Needs the extras `plot`, `train` and `video`.
Run from any folder:
python scripts/make_video.py [--out outputs/video/rivet_demo.mp4] [--sheet outputs/video/sheet.png] [--jobs 5]
"""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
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
FPS = 60
FRAME_S = 0.016  # between two recorded positions
IMAGE_S = 0.1  # the policy gets a new image this often
SIZE = (1920, 1080)
MARGIN, GAP = 48, 20
SIDE = 384  # width of the camera images: 2 and 3 times their own size, so every pixel stays a square
LEFT = SIZE[0] - MARGIN - SIDE  # of the column with the camera images
BAR = SIZE[1] - MARGIN - 164  # top of the cards at the bottom
DARK, GLASS = (13, 13, 20), (20, 20, 30)
LIGHT, SOFT, LINE = (246, 246, 250), (176, 176, 194), (92, 92, 116)
ACCENT, GOOD, BAD = (167, 139, 250), (94, 222, 153), (255, 138, 118)
TYPE_S, READ_S, END_S = 1.3, 1.2, 1.6  # a sentence is typed, its command is shown, and the end stands still
FADE_S = 0.35  # from and to dark, between two parts
LETTERS_PER_S = 40
FONT = "bahnschrift.ttf"  # comes with Windows; elsewhere the font of Pillow is used
WEIGHTS = {"regular": 380, "bold": 620}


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
LABELS = ("Fetch", "Sort", "Tidy", "Refuse", "Failure")  # one for each scene, in their order
REFUSED = "Pour the liquid from the glass vial into the drinking glass."
REFUSAL = "The robot can only fetch, sort and tidy"
REFUSED_S = 3.5
TITLE_S, RESULTS_S = 5.0, 10.0


@lru_cache(maxsize=None)
def font(size, weight="regular"):
    try:
        face = ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size)
    face.set_variation_by_axes([WEIGHTS[weight], 100])
    return face


def command_parts(told):
    """`sort nut right_bin` as `sort`, `nut` and `right bin`."""
    return [part.replace("hand_over", "hand-over").replace("_", " ") for part in told.split()]


def recorded_index(time_s, speed, count):
    """Which recorded position the video shows `time_s` after the motion began."""
    return min(round(time_s * speed / FRAME_S), count - 1)


def ease(share):
    """From 0 to 1 with a soft start and end."""
    share = min(max(share, 0.0), 1.0)
    return share * share * (3 - 2 * share)


@lru_cache(maxsize=None)
def rounded(size, radius, outline=0):
    """Mask of a rounded box with smooth edges, or only of its outline."""
    mask = Image.new("L", (4 * size[0], 4 * size[1]))
    box = (0, 0, mask.width - 1, mask.height - 1)
    if outline:
        ImageDraw.Draw(mask).rounded_rectangle(box, 4 * radius, outline=255, width=4 * outline)
    else:
        ImageDraw.Draw(mask).rounded_rectangle(box, 4 * radius, fill=255)
    return mask.resize(size, Image.Resampling.LANCZOS)


def faded(mask, share):
    return mask if share >= 1 else mask.point(lambda value: round(value * share))


def card(sheet, box, radius=22, share=1.0):
    """A dark pane of frosted glass: what lies behind it is blurred."""
    size = (box[2] - box[0], box[3] - box[1])
    behind = sheet.crop(box).reduce(16).resize(size, Image.Resampling.BICUBIC)
    sheet.paste(Image.blend(behind, Image.new("RGB", size, GLASS), 0.74), box[:2], faded(rounded(size, radius), share))
    sheet.paste(LINE, box, faded(rounded(size, radius, 1), 0.6 * share))


def chip(sheet, corner, text, color, share=1.0, size=27):
    """A small label with a tinted background. Returns where the next one begins."""
    width = round(font(size, "bold").getlength(text)) + 2 * 20
    box = (*corner, corner[0] + width, corner[1] + size + 21)
    shape = (width, size + 21)
    sheet.paste(color, box, faded(rounded(shape, shape[1] // 2), 0.2 * share))
    sheet.paste(color, box, faded(rounded(shape, shape[1] // 2, 2), 0.75 * share))
    ink = Image.new("L", shape)
    ImageDraw.Draw(ink).text((20, shape[1] // 2), text, 255, font(size, "bold"), anchor="lm")
    sheet.paste(tuple((c + 2 * w) // 3 for c, w in zip(color, LIGHT)), box, faded(ink, share))
    return box[2] + 12


def wrapped(text, width, used):
    """Lines of a text that fit into a width."""
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if used.getlength(longer) <= width:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


@lru_cache(maxsize=None)
def shade():
    """Darkens the edges of the picture, the left one most of all."""
    x, y = np.linspace(0, 1, SIZE[0]), np.linspace(0, 1, SIZE[1])[:, None]
    dark = np.clip(0.97 - 1.55 * x, 0, 1) + 0.0 * y
    return Image.fromarray((255 * dark).astype(np.uint8))


class Stage:
    """Draws one recorded scene with its camera images and the text on top."""

    def __init__(self, clip):
        path = TEST / "scenes" / f"sentence_{clip.task}_{clip.seed}.npz"
        with np.load(path) as file:
            self.frames, about = file["frames"], json.loads(str(file["about"]))
        self.row = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if self.row["success"] != clip.success:
            raise ValueError(f"{path.name} did not end as the video says")
        self._robot = Robot(SCENE, about["kinds"])
        self._observer = Observer(self._robot, load_config("observation"))
        self._large = Robot(SCENE, about["kinds"])  # its own model, so the camera images keep their colours
        self._renderer = mujoco.Renderer(self._prepare(self._large.model), SIZE[1], SIZE[0])
        self._shown, self._images = None, {}
        self.camera = mujoco.MjvCamera()
        self.aim(0.5)

    @staticmethod
    def _prepare(model):
        """A larger picture, finer shadows and a dark room. Only colours change, nothing of the scene itself."""
        model.vis.global_.offwidth, model.vis.global_.offheight = SIZE
        model.vis.quality.offsamples, model.vis.quality.shadowsize = 8, 8192
        for name, factor in (("sky", 0.17), ("floor", 0.42)):
            number = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, name)
            start = model.tex_adr[number]
            size = model.tex_height[number] * model.tex_width[number] * model.tex_nchannel[number]
            pixels = model.tex_data[start : start + size]
            pixels[:] = (factor * pixels.astype(float)).astype(np.uint8)
        return model

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._renderer.close()
        self._observer.close()

    def aim(self, share):
        """The camera drifts a little from the start of a scene (0) to its end (1)."""
        self.camera.lookat[:] = [-0.19, 0.25, 0.085]
        self.camera.distance = 1.36 - 0.07 * share
        self.camera.azimuth, self.camera.elevation = -92.5 + 5 * share, -32

    def view(self, index):
        self._large.data.qpos[:] = self.frames[index]
        mujoco.mj_forward(self._large.model, self._large.data)
        self._renderer.update_scene(self._large.data, self.camera)
        return Image.fromarray(self._renderer.render())

    def _look(self, index):
        """Like the policy, the camera images see the bench only ten times a second."""
        moment = int(index * FRAME_S / IMAGE_S + 1e-6)
        if moment != self._shown:
            self._robot.data.qpos[:] = self.frames[min(round(moment * IMAGE_S / FRAME_S), len(self.frames) - 1)]
            mujoco.mj_forward(self._robot.model, self._robot.data)
            self._images, self._shown = self._observer.images(), moment

    def picture(self, index, sentence, told="", speed=1, end="", good=True, source="", refusal="", shown=1.0,
                caret=False,
                label=""):
        """The whole picture at one recorded position. `shown` fades in what was read."""
        self._look(index)
        sheet = self.view(index)
        top = MARGIN
        for name, text in (("overhead_cam", "Overhead camera"), ("wrist_cam", "Wrist camera")):
            image = Image.fromarray(self._images[name])
            height = round(SIDE * image.height / image.width)
            card(sheet, (LEFT, top, LEFT + SIDE, top + 46 + height))
            draw = ImageDraw.Draw(sheet)
            draw.text((LEFT + 18, top + 23), text, LIGHT, font(21, "bold"), anchor="lm")
            size = f"{image.width} × {image.height}"
            draw.text((LEFT + SIDE - 18, top + 23), size, SOFT, font(18), anchor="rm")
            large = image.resize((SIDE, height), Image.Resampling.NEAREST)
            mask = rounded((SIDE, height + 30), 22).crop((0, 30, SIDE, height + 30))
            sheet.paste(large, (LEFT, top + 46), mask)
            top += 46 + height + GAP
        if label:
            number, _, word = label.partition(" ")
            draw = ImageDraw.Draw(sheet)
            draw.text((MARGIN + 4, MARGIN + 36), number, ACCENT, font(30, "bold"), anchor="ls")
            draw.text((MARGIN + 52, MARGIN + 36), word, LIGHT, font(64, "bold"), anchor="ls")
        self._bar(sheet, sentence, told, refusal, shown, caret)
        self._state(sheet, speed, end, good, source, refusal)
        return sheet

    @staticmethod
    def _bar(sheet, sentence, told, refusal, shown, caret):
        """What the user typed, and what the reader made of it."""
        box = (MARGIN, BAR, LEFT - GAP, SIZE[1] - MARGIN)
        card(sheet, box)
        draw, left, line = ImageDraw.Draw(sheet), MARGIN + 30, BAR + 52
        draw.text((left, line), "›", ACCENT, font(46, "bold"), anchor="lm")
        draw.text((left + 34, line), sentence, LIGHT, font(38, "bold"), anchor="lm")
        if caret:
            end = left + 38 + round(font(38, "bold").getlength(sentence))
            draw.rectangle((end, line - 20, end + 3, line + 22), ACCENT)
        if not told and not refusal:
            return
        text = "Refused" if refusal else "Read as"
        ink = tuple(round(g + (s - g) * shown) for g, s in zip(GLASS, SOFT))
        top = BAR + 96
        if refusal:
            left = chip(sheet, (left, top), text, BAD, shown) + 8
            ImageDraw.Draw(sheet).text((left, top + 24), refusal, ink, font(27), anchor="lm")
            return
        draw.text((left, top + 24), text, ink, font(25), anchor="lm")
        left += round(font(25).getlength(text)) + 20
        for part in command_parts(told):
            left = chip(sheet, (left, top), part, ACCENT, shown)

    @staticmethod
    def _state(sheet, speed, end, good, source, refusal):
        """How fast the scene is played, or how it ended."""
        card(sheet, (LEFT, BAR, LEFT + SIDE, SIZE[1] - MARGIN))
        draw, left = ImageDraw.Draw(sheet), LEFT + 24
        if end:
            color, (word, _, reason) = GOOD if good else BAD, end.partition(": ")
            draw.ellipse((left, BAR + 26, left + 34, BAR + 60), color)
            mark = [(9, 18), (15, 24), (25, 11)] if good else [(11, 11), (23, 23), (17, 17), (23, 11), (11, 23)]
            draw.line([(left + x, BAR + 26 + y) for x, y in mark], GLASS, 4, joint="curve")
            draw.text((left + 48, BAR + 43), word, color, font(34, "bold"), anchor="lm")
            for number, text in enumerate(wrapped(reason[:1].upper() + reason[1:], SIDE - 48, font(20))):
                draw.text((left, BAR + 80 + 24 * number), text, LIGHT, font(20), anchor="lm")
        else:
            words = ("Stays still", "") if refusal else (f"{speed}×", "real time" if speed == 1 else "playback speed")
            draw.text((left, BAR + 43), words[0], LIGHT, font(34, "bold"), anchor="lm")
            draw.text((left + 14 + font(34, "bold").getlength(words[0]), BAR + 46), words[1], SOFT, font(23), anchor="lm")
        draw.text((left, SIZE[1] - MARGIN - 26), source, SOFT, font(18), anchor="lm")


def typed(sentence, time_s):
    """The part of a sentence that is typed by now."""
    return sentence[: int(time_s * max(LETTERS_PER_S, len(sentence) / TYPE_S))]


def title(picture_s=TITLE_S):
    """The robot, slowly passed by the camera, with the name of the project."""
    with Stage(CLIPS[-1]) as stage:
        for number in range(round(picture_s * FPS)):
            share = number / (picture_s * FPS)
            stage.camera.azimuth, stage.camera.elevation = -138 + 34 * share, -20
            # The camera looks past the robot, so that it stands to the right of the text.
            angle = np.radians(stage.camera.azimuth)
            stage.camera.lookat[:] = [-0.3 * np.sin(angle), 0.22 + 0.3 * np.cos(angle), 0.24]
            stage.camera.distance = 1.5 - 0.1 * share
            sheet = stage.view(0)
            sheet.paste(DARK, (0, 0, *SIZE), shade())
            draw = ImageDraw.Draw(sheet)
            for delay, left, top, text, color, used in (
                (0.1, 110, 400, "RIVET", LIGHT, font(190, "bold")),
                (0.45, 122, 548, "A robot arm that follows", LIGHT, font(50)),
                (0.45, 122, 612, "typed English instructions", LIGHT, font(50)),
                (0.8, 122, 720, "7 joints, three fingers, two cameras.", SOFT, font(29)),
                (0.8, 122, 762, "Everything is simulation.", SOFT, font(29)),
                (1.1, 122, SIZE[1] - 80, "Scenes picked from a test of 300 runs with sentences", SOFT, font(23)),
            ):
                come = ease((number / FPS - delay) / 0.6)
                if come:
                    ink = Image.new("L", SIZE)
                    ImageDraw.Draw(ink).text((left, top + 24 * (1 - come)), text, 255, used, anchor="lm")
                    sheet.paste(color, (0, 0, *SIZE), faded(ink, come))
            draw.rounded_rectangle((124, 262, 124 + 90 * ease((number / FPS - 0.1) / 0.6), 268), 3, ACCENT)
            yield sheet


def play(clip, label=""):
    """One scene: the sentence is typed and read, then the robot moves."""
    with Stage(clip) as stage:
        sentence, told, count = stage.row["sentence"], stage.row["told"], len(stage.frames)
        source = f"Picked test scene, seed {clip.seed}"
        motion_s, still_s = (count - 1) * FRAME_S / clip.speed, END_S if clip.success else 2 * END_S
        first_s = TYPE_S + READ_S
        whole_s = first_s + motion_s + still_s
        for number in range(round(whole_s * FPS)):
            time_s = number / FPS
            stage.aim(ease(time_s / whole_s))
            index = recorded_index(max(time_s - first_s, 0.0), clip.speed, count)
            yield stage.picture(
                index, typed(sentence, time_s), told if time_s >= TYPE_S else "", clip.speed,
                clip.end if time_s >= first_s + motion_s else "", clip.success, source,
                shown=ease((time_s - TYPE_S) / 0.3), caret=time_s < TYPE_S, label=label,
            )


def refuse(label=""):
    """A sentence that the reader refused in the test. The robot does not move."""
    with (TEST / "reading.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["method"] == "reader" and row["sentence"] == REFUSED]
    if [row["read"] for row in rows] != ["refuse"]:
        raise ValueError("the reader did not refuse this sentence in the test")
    with Stage(next(clip for clip in CLIPS if clip.task == "tidy")) as stage:
        for number in range(round((TYPE_S + REFUSED_S) * FPS)):
            time_s = number / FPS
            stage.aim(ease(time_s / (TYPE_S + REFUSED_S)))
            yield stage.picture(
                0, typed(REFUSED, time_s), refusal=REFUSAL if time_s >= TYPE_S else "", source="Picked test sentence",
                shown=ease((time_s - TYPE_S) / 0.3), caret=time_s < TYPE_S, label=label,
            )


def results():
    """The numbers of the saved tests, including what was missed. The bars grow at the start."""
    page = ResultsPage(REPOSITORY)
    final, third = page.final["methods"], page.language[-1]
    read, new = third["reading"]["reader"], page.new["methods"]["policy"]
    asked = np.sum([read[f"outside, {task}"] for task in TASKS], axis=0)
    refused = read["outside, refuse"]
    check, met = next(item for item in third["checks"].items() if item[0].startswith("outside refused"))
    names = {kind: kind.replace("_", " ") for kind in new}
    found = max(new, key=lambda kind: new[kind]["solved"])
    others = [f"{names[kind]} {result['solved']}" for kind, result in new.items() if kind != found]
    facts = (
        (f"{asked[0]} of {asked[1]}", "commands written by another AI, read right", LIGHT),
        (f"{refused[0]} of {refused[1]}", f"sentences refused that it should refuse. Limit {'met' if met else 'missed'}: "
         f"{check.split(', ')[1]}", LIGHT if met else BAD),
        (f"{new[found]['solved']} of {new[found]['scenes']}", f"{names[found]}s placed, an object it never learned. "
         f"Others: {', '.join(others)}", LIGHT),
    )
    columns = ((430, "Policy, right command given", ACCENT), (900, "Policy, typed sentence", ACCENT),
               (1370, "Classical controller", SOFT))
    width = 400
    for number in range(round(RESULTS_S * FPS)):
        grown = ease((number / FPS - 0.3) / 1.1)
        sheet = Image.new("RGB", SIZE, DARK)
        draw = ImageDraw.Draw(sheet)
        draw.text((110, 104), "Results", LIGHT, font(72, "bold"), anchor="lm")
        draw.text((112, 168), "Scenes solved, out of 100 new ones per task and column", SOFT, font(27), anchor="lm")
        for left, text, _ in columns:
            draw.text((left, 246), text, SOFT, font(25), anchor="lm")
        for row, task in enumerate(TASKS):
            line = 322 + 108 * row
            draw.text((112, line), task.capitalize(), LIGHT, font(42, "bold"), anchor="lm")
            counts = (final["policy"][task], third["scenes"]["sentence"][task], final["controller"][task])
            for (left, _, color), result in zip(columns, counts):
                share = result["solved"] / result["scenes"]
                draw.text((left, line - 8), str(round(grown * result["solved"])), LIGHT, font(50, "bold"), anchor="lm")
                sheet.paste((40, 40, 54), (left, line + 30, left + width, line + 40), rounded((width, 10), 5))
                length = max(round(width * share * grown), 10)
                sheet.paste(color, (left, line + 30, left + length, line + 40), rounded((length, 10), 5))
        for place, (value, text, color) in enumerate(facts):
            left = 110 + place * (553 + 20)
            card(sheet, (left, 652, left + 553, 852))
            draw = ImageDraw.Draw(sheet)
            draw.text((left + 28, 706), value, color, font(46, "bold"), anchor="lm")
            for row, line in enumerate(wrapped(text, 553 - 56, font(24))):
                draw.text((left + 28, 766 + 34 * row), line, SOFT, font(24), anchor="lm")
        for row, text in enumerate((
            "The controller reads exact object poses. The policy gets camera images, its joints and the command.",
            "Recorded poses were labels in training. Everything is simulation, nothing ran on real hardware.",
        )):
            draw.text((112, 906 + 36 * row), text, SOFT, font(24), anchor="lm")
        draw.text((112, 1014), "github.com/luminolous/RIVET", ACCENT, font(30, "bold"), anchor="lm")
        yield sheet


def numbered(place):
    return f"{place + 1:02d} {LABELS[place]}"


PARTS = {
    "title": title,
    **{clip.task: (lambda clip=clip, n=n: play(clip, numbered(n))) for n, clip in enumerate(CLIPS)},
    "refused": lambda: refuse(numbered(3)),
    "failure": lambda: play(FAILURE, numbered(4)),
    "results": results,
}
"""The parts of the video in order. Each one is rendered by its own process."""


def render(name, path):
    """Write one part as a film, and keep a picture every 5 s for the overview."""
    writer = imageio_ffmpeg.write_frames(str(path), SIZE, fps=FPS, codec="libx264", quality=None, macro_block_size=2,
                                         output_params=["-crf", "19", "-preset", "medium"])
    writer.send(None)
    images, kept, count = PARTS[name](), [], 0
    waiting = []  # the last pictures, which are faded out when it is clear that they are the last
    fade = round(FADE_S * FPS)

    def write(image, share):
        nonlocal count
        if count % (5 * FPS) == 2 * FPS:
            kept.append(image.resize((640, 360)))
        if share < 1:
            image = Image.blend(Image.new("RGB", SIZE, DARK), image, ease(share))
        writer.send(np.asarray(image).tobytes())
        count += 1

    for image in images:
        waiting.append(image)
        if len(waiting) > fade:
            write(waiting.pop(0), (count + 1) / fade)
    for number, image in enumerate(waiting):
        write(image, 1 - (number + 1) / fade)
    writer.close()
    return count, kept


def save_sheet(path, kept):
    """Small copies of some pictures, to check the video without playing it."""
    (width, height), columns = kept[0].size, 3
    sheet = Image.new("RGB", (columns * width, -(-len(kept) // columns) * height))
    for number, image in enumerate(kept):
        sheet.paste(image, (number % columns * width, number // columns * height))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description="Render the demo video")
    parser.add_argument("--out", type=Path, default=REPOSITORY / "outputs" / "video" / "rivet_demo.mp4")
    parser.add_argument("--sheet", type=Path, help="also save an overview of pictures every 5 s")
    parser.add_argument("--jobs", type=int, default=5, help="processes that render at the same time")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        paths = [Path(folder) / f"{name}.mp4" for name in PARTS]
        with ProcessPoolExecutor(args.jobs) as pool:
            parts = list(pool.map(render, PARTS, paths))
        listing = Path(folder) / "parts.txt"
        listing.write_text("".join(f"file '{path.name}'\n" for path in paths), encoding="utf-8")
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-i", str(listing),
             "-c", "copy", "-movflags", "+faststart", str(args.out)],
            check=True,
        )
    begin = 0
    for name, (count, _) in zip(PARTS, parts):
        print(f"{begin / FPS:5.1f} s  {name}")
        begin += count
    if args.sheet:
        save_sheet(args.sheet, [image for _, kept in parts for image in kept])
    print(f"wrote {args.out}: {begin / FPS:.1f} s, {args.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
