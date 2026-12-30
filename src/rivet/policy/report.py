"""Charts and tables of a finished training run, for `notebooks/training.ipynb`.

Everything is read from the dataset, the logs, the checkpoint and the evaluated scenes. Nothing is trained here.
Needs Matplotlib and Pillow, which come with the `plot` extra.
"""

from __future__ import annotations

import csv
import html
import io
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
import yaml
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

from rivet.data import DemonstrationDataset
from rivet.envs.actions import HAND, POSITION, ROTATION
from rivet.envs.bench_env import SCENE
from rivet.policy.execution import load_model
from rivet.policy.samples import CommandEncoder, PolicySamples
from rivet.sim import ARM_JOINTS, Robot
from rivet.tasks import TASKS, load_layout

INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e4e4e4", "#b8b8b8"
COLORS = ("#257de0", "#f47230", "#00b894")
TASK_COLORS = dict(zip(TASKS, COLORS))
STYLE = {
    "figure.dpi": 90,
    "figure.constrained_layout.use": True,
    "axes.edgecolor": NEUTRAL,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.labelcolor": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "font.size": 9,
    "legend.frameon": False,
}
FRAME_S = 0.016  # time between two frames of scripts/demo_policy.py
_STRIP_SIZE = (320, 200)
_PROXIMAL = slice(HAND.start, HAND.stop, 2)


class Table:
    """Rows with a header that a notebook shows as a table."""

    def __init__(self, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        self.header, self.rows = list(header), [list(row) for row in rows]

    def _repr_html_(self) -> str:
        def line(values: Sequence[Any], tag: str) -> str:
            sides = ["left"] + ["right"] * (len(values) - 1)
            cells = (f'<{tag} style="text-align:{s}">{html.escape(str(v))}</{tag}>' for s, v in zip(sides, values))
            return f"<tr>{''.join(cells)}</tr>"

        body = "".join(line(row, "td") for row in self.rows)
        return f"<table><thead>{line(self.header, 'th')}</thead><tbody>{body}</tbody></table>"


class Picture:
    """An image that a notebook stores as JPEG, which keeps the file small."""

    def __init__(self, image: Image.Image) -> None:
        self.image = image

    def _repr_jpeg_(self) -> bytes:
        data = io.BytesIO()
        self.image.save(data, "JPEG", quality=85)
        return data.getvalue()


def read_table(path: Path) -> dict[str, np.ndarray]:
    """The columns of a log with numbers only."""
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}


def read_scenes(path: Path) -> list[dict[str, Any]]:
    """The rows that `scripts/evaluate_policy.py` wrote, one per scene."""
    with path.open(newline="", encoding="utf-8") as file:
        return [{**row, "success": row["success"] == "True"} for row in csv.DictReader(file)]


def count_success(scenes: Iterable[Mapping[str, Any]], *keys: str) -> dict[tuple[str, ...], tuple[int, int]]:
    """Solved and all scenes for each combination of `keys`. Scenes with an empty value are left out."""
    solved: Counter[tuple[str, ...]] = Counter()
    total: Counter[tuple[str, ...]] = Counter()
    for scene in scenes:
        group = tuple(scene[key] for key in keys)
        if all(group):
            total[group] += 1
            solved[group] += scene["success"]
    return {group: (solved[group], count) for group, count in total.items()}


def success_range(solved: int, total: int) -> tuple[float, float]:
    """Success rates that fit the result with 95% confidence (Wilson score interval)."""
    z = 1.96
    share, spread = solved / total, z * z / total
    middle = (share + spread / 2) / (1 + spread)
    half = z * math.sqrt(share * (1 - share) / total + spread / (4 * total)) / (1 + spread)
    return max(0.0, middle - half), min(1.0, middle + half)


def comparison_table(summary: Mapping[str, Any]) -> Table:
    """Policy and classical controller in the final test, from the `summary.json` of `scripts/test_policy.py`."""
    rows = []
    for method, tasks in summary["methods"].items():
        for task, result in tasks.items():
            low, high = result["range"]
            solved, spread = f"{result['solved']} of {result['scenes']}", f"{100 * low:.0f} to {100 * high:.0f}%"
            jerk = f"{result['jerk_rms']:.0f}", f"{result['jerk_99']:.0f}"
            rows.append([f"{method}, {task}", solved, spread, f"{result['time_s']:.1f}", *jerk])
    return Table(["Method, task", "Solved", "95% range", "Mean time (s)", "Jerk rms (rad/s3)", "Jerk 99%"], rows)


class TrainingReport:
    """One training run with its dataset and the scenes it was tested on."""

    def __init__(self, repository: Path, run: str) -> None:
        plt.rcParams.update(STYLE)
        self._configs = repository / "configs"
        self._dataset = repository / self._config("dataset")["folder"]
        self._runs = repository / "outputs" / "runs"
        self._final = repository / "outputs" / "final_test" / "test"
        self._folder = self._runs / run
        self.info = json.loads((self._folder / "run.json").read_text(encoding="utf-8"))
        self._layout = load_layout(self._config("tasks"))
        self._data: dict[str, DemonstrationDataset] = {}

    def _config(self, name: str) -> dict[str, Any]:
        return yaml.safe_load((self._configs / f"{name}.yaml").read_text(encoding="utf-8"))

    def _moves(self, split: str) -> DemonstrationDataset:
        if split not in self._data:
            count, tasks = self.info["config"]["action_count"], self.info["config"]["tasks"]
            self._data[split] = DemonstrationDataset(self._dataset / f"{split}.h5", count, tasks=tasks)
        return self._data[split]

    # Dataset

    def dataset_table(self) -> Table:
        rate = self._config("environment")["policy_rate_hz"]
        rows = []
        for split in ("train", "validation"):
            data = self._moves(split)
            seeds = {info["seed"] for info in data.infos}
            moves = Counter(info["task"] for info in data.infos)
            numbers = (len(seeds), len(data.infos), *(moves[task] for task in TASKS), len(data))
            rows.append([split, *(f"{n:,}" for n in numbers), f"{len(data) / rate / 60:.0f} min"])
        return Table(["Split", "Scenes", "Moves", *(f"{t.title()} moves" for t in TASKS), "Moments", "Time"], rows)

    def camera_images(self, episode: int = 0, count: int = 5) -> Picture:
        """What both cameras see at a few moments of one training move."""
        data = self._moves("train")
        first = sum(data.length(i) for i in range(episode))
        steps = np.linspace(0, data.length(episode) - 1, count).round().astype(int)
        samples = [data[first + int(step)] for step in steps]
        rate = self._config("environment")["policy_rate_hz"]
        rows = [[Image.fromarray(sample[camera]) for sample in samples] for camera in ("overhead_cam", "wrist_cam")]
        texts = [[f"{camera}, {step / rate:.1f} s" for step in steps] for camera in ("overhead_cam", "wrist_cam")]
        info = data.infos[episode]
        return Picture(_grid(rows, texts, f"{info['task']} {info['kind']}, seed {info['seed']}", 192))

    def moves_per_object(self) -> Figure:
        counts = Counter((info["kind"], info["task"]) for info in self._moves("train").infos)
        kinds = sorted(self._layout.homes, key=lambda kind: sum(counts[kind, task] for task in TASKS))
        figure, axes = plt.subplots(figsize=(8, 3.4))
        left = np.zeros(len(kinds))
        for task in TASKS:
            width = np.array([counts[kind, task] for kind in kinds])
            axes.barh(_words(kinds), width, 0.65, left, color=TASK_COLORS[task], edgecolor="white", label=task)
            left += width
        for row, total in enumerate(left):
            axes.text(total + 2, row, f"{total:.0f}", va="center", color=INK)
        axes.grid(False, axis="y")
        axes.set(title="Training moves per object", xlabel="moves")
        axes.legend(loc="lower right")
        return _done(figure)

    # Model

    def architecture(self) -> Figure:
        settings, count = self.info["config"]["model"], self.info["config"]["action_count"]
        figure, axes = plt.subplots(figsize=(10, 3.7))
        axes.set(xlim=(0, 100), ylim=(0, 38))
        axes.axis("off")
        columns = [
            (0, 15, [("overhead_cam\n192 x 128", 1), ("wrist_cam\n128 x 128", 1), ("robot state", 0), ("command", 0)]),
            (20, 17, [("object finder", 1), ("object finder", 1)]),
            (42, 15, [("object to move", 0), ("its free slot", 0), ("state, hand pose", 0), ("task, kind, place", 0)]),
        ]
        rows = (30, 21, 12, 3)
        for x, width, boxes in columns:
            for y, (text, tone) in zip(rows, boxes):
                _box(axes, x, y, width, 6, text, tone)
        layers = settings["encoder_layers"], settings["decoder_layers"]
        _box(axes, 62, 8, 10, 23, f"encoder\n{layers[0]} layers\n{settings['width']} wide", 2)
        _box(axes, 76, 8, 10, 23, f"decoder\n{layers[1]} layers\n{count} queries", 2)
        _box(axes, 90, 8, 10, 23, f"{count} actions\nhand pose,\nfingers", 0)
        arrows = [((15, y), (20, y)) for y in (33, 24)] + [((37, 33), (42, 33)), ((37, 24), (42, 24))]
        arrows += [((37, 32), (42, 26)), ((37, 25), (42, 31))]
        arrows += [((15, y), (42, y)) for y in (15, 6)]
        arrows += [((57, y), (62, min(max(y, 11), 28))) for y in (33, 24, 15, 6)]
        arrows += [((72, 19.5), (76, 19.5)), ((86, 19.5), (90, 19.5))]
        for begin, end in arrows:
            axes.annotate("", end, begin, arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1, "shrinkA": 1})
        axes.set_title("Recorded object poses are labels in training. They are never an input.")
        return _done(figure)

    def parameter_table(self) -> Table:
        names = {"readers": "Input layers", "encoder": "Encoder", "decoder": "Decoder", "answer": "Output layer"}
        names["tokens"] = "Learned tokens"
        rows = [[names[name], f"{count:,}"] for name, count in self.info["parameters_by_part"].items()]
        rows.append(["Policy", f"{self.info['parameters']:,}"])
        total = self.info["parameters"]
        for camera, run in self.info["config"]["finders"].items():
            count = json.loads((self._runs / run / "run.json").read_text(encoding="utf-8"))["parameters"]
            rows.append([f"Object finder, {camera}", f"{count:,}"])
            total += count
        return Table(["Part", "Parameters"], [*rows, ["All", f"{total:,}"]])

    # Training

    def training_table(self) -> Table:
        log, checks = read_table(self._folder / "training.csv"), read_table(self._folder / "validation.csv")
        settings, best = self.info["config"]["training"], int(checks["loss"].argmin())
        rows = [
            ["Device", self.info["device"]],
            ["Steps", f"{settings['steps']:,}"],
            ["Batch size", settings["batch_size"]],
            ["Time", f"{log['seconds'].sum() / 60:.0f} min"],
            ["Peak GPU memory", f"{log['gpu_memory_mb'].max():.0f} MB"],
            ["Final loss, training moves", f"{checks['training_loss'][-1]:.4f}"],
            ["Final loss, validation moves", f"{checks['loss'][-1]:.4f}"],
            ["Lowest validation loss", f"{checks['loss'][best]:.4f} at step {checks['step'][best]:,.0f}"],
            ["Git commit", self.info["git_commit"][:7]],
        ]
        return Table(["Run", self._folder.name], rows)

    def training_curves(self) -> Figure:
        log, checks = read_table(self._folder / "training.csv"), read_table(self._folder / "validation.csv")
        figure, axes = plt.subplot_mosaic([["loss", "rate"], ["loss", "memory"]], figsize=(10, 4), width_ratios=(3, 2))
        loss = axes["loss"]
        loss.plot(log["step"], log["loss"], color=NEUTRAL, lw=1, label="training batches")
        loss.plot(checks["step"], checks["training_loss"], color=COLORS[0], lw=2, label="training moves")
        loss.plot(checks["step"], checks["loss"], color=COLORS[1], lw=2, label="validation moves")
        loss.set_yscale("log")
        ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
        loss.set_yticks(ticks, [str(tick) for tick in ticks])
        loss.minorticks_off()
        loss.set(title="Loss", xlabel="step")
        loss.legend()
        axes["rate"].plot(log["step"], log["learning_rate"] * 1e4, color=COLORS[0], lw=2)
        axes["rate"].set(title="Learning rate (1e-4)", ylim=(0, None))
        axes["memory"].plot(log["step"], log["gpu_memory_mb"], color=COLORS[0], lw=2)
        axes["memory"].set(title="Peak GPU memory (MB)", xlabel="step", ylim=(0, log["gpu_memory_mb"].max() * 1.3))
        for part in axes.values():
            part.xaxis.set_major_formatter(lambda step, _: f"{step / 1000:.0f}k" if step else "0")
        return _done(figure)

    # Success

    def scenes(self, name: str) -> list[dict[str, Any]]:
        """Rows of one file in the `evaluations` folder of the run."""
        return read_scenes(self._folder / "evaluations" / f"{name}.csv")

    def final_scenes(self) -> list[dict[str, Any]]:
        """Rows of the policy in the final test."""
        return read_scenes(self._final / "policy.csv")

    def final_comparison(self) -> Table:
        return comparison_table(json.loads((self._final / "summary.json").read_text(encoding="utf-8")))

    def success_per_task(self, scenes: Sequence[Mapping[str, Any]], targets: Mapping[str, float], title: str) -> Figure:
        counts = count_success(scenes, "task")
        figure, axes = plt.subplots(figsize=(8, 2.4))
        for row, task in enumerate(reversed(TASKS)):
            solved, total = counts[task,]
            share, (low, high) = solved / total, success_range(solved, total)
            axes.barh(row, 100 * share, 0.55, color=TASK_COLORS[task])
            axes.plot([100 * low, 100 * high], [row, row], color=INK, lw=1.2, label="95% range" if not row else None)
            target = 100 * targets[task]
            axes.plot([target] * 2, [row - 0.4, row + 0.4], color=INK, lw=2, ls=":", label=None if row else "target")
            axes.text(102, row, f"{solved} of {total}", va="center")
        axes.set_yticks(range(len(TASKS)), list(reversed(TASKS)))
        axes.set(title=title, xlabel="solved scenes (%)", xlim=(0, 100))
        axes.grid(False, axis="y")
        axes.legend(loc="upper left", bbox_to_anchor=(1.18, 1))
        return _done(figure)

    def success_per_object(self, scenes: Sequence[Mapping[str, Any]]) -> Figure:
        """Only fetch and sort name one kind of object."""
        counts = count_success(scenes, "task", "kind")
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for part, task in zip(axes, ("fetch", "sort")):
            kinds = sorted((kind for name, kind in counts if name == task), reverse=True)
            for row, kind in enumerate(kinds):
                solved, total = counts[task, kind]
                part.barh(row, 100 * solved / total, 0.65, color=TASK_COLORS[task])
                part.text(102, row, f"{solved} of {total}", va="center")
            part.set_yticks(range(len(kinds)), _words(kinds))
            part.set(title=task.title(), xlabel="solved scenes (%)", xlim=(0, 100), ylim=(-0.6, len(kinds) - 0.4))
            part.grid(False, axis="y")
        return _done(figure)

    def failure_table(self, scenes: Sequence[Mapping[str, Any]]) -> Table:
        causes = Counter((scene["cause"], scene["task"]) for scene in scenes if not scene["success"])
        names = sorted({cause for cause, _ in causes}, key=lambda c: -sum(causes[c, task] for task in TASKS))
        rows = [[name, *(causes[name, task] for task in TASKS)] for name in names]
        rows.append(["all failures", *(sum(causes[name, task] for name in names) for task in TASKS)])
        return Table(["Cause", *(task.title() for task in TASKS)], rows)

    # Actions

    def predict_moves(self, split: str = "validation") -> list[dict[str, Any]]:
        """Recorded and predicted actions at every moment of the moves that the policy did not learn from."""
        path = max((self._folder / "checkpoints").glob("step_*.pt"))
        model, config, _ = load_model(path)
        with np.load(self._dataset / f"{split}_objects.npz") as file:
            names = [name.removesuffix("/slot") for name in file.files if name.endswith("/slot")]
            entries = ("estimates", "slot", "follows_recording")
            found = {name: {entry: file[f"{name}/{entry}"] for entry in entries} for name in names}
        encoder, symmetry = CommandEncoder(self._layout), self._config("finder")["symmetry"]
        samples = PolicySamples(self._dataset / f"{split}.h5", config, encoder, found, symmetry)
        loader = torch.utils.data.DataLoader(samples, 512)
        parts = [(batch["actions"].numpy(), batch["is_real"].numpy(), model.predict(batch).numpy()) for batch in loader]
        recorded, real, predicted = (np.concatenate(part) for part in zip(*parts))
        data, moves, begin = self._moves(split), [], 0
        for episode, (name, info) in enumerate(zip(data.names, data.infos)):
            if found[name]["follows_recording"]:
                rows = slice(begin, begin + data.length(episode))
                kept = {"recorded": recorded[rows], "real": real[rows], "predicted": predicted[rows]}
                moves.append({"info": info, **kept})
                begin = rows.stop
        return moves

    def compare_actions(self, moves: Sequence[Mapping[str, Any]]) -> Figure:
        """The next action at every moment of the first move of each task."""
        rate = self._config("environment")["policy_rate_hz"]
        chosen = [next(move for move in moves if move["info"]["task"] == task) for task in TASKS]
        quantities: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
            ("hand x (m)", lambda a: a[:, POSITION][:, 0]),
            ("hand y (m)", lambda a: a[:, POSITION][:, 1]),
            ("hand z (m)", lambda a: a[:, POSITION][:, 2]),
            ("hand turn (deg)", _turn_deg),
            ("fingers (deg)", lambda a: np.degrees(a[:, _PROXIMAL].mean(1))),
        ]
        figure, axes = plt.subplots(len(quantities), 3, figsize=(10, 7.5), sharex="col", sharey="row")
        for column, move in enumerate(chosen):
            recorded, predicted = move["recorded"][:, 0], move["predicted"][:, 0]
            times = np.arange(len(recorded)) / rate
            for row, (name, read) in enumerate(quantities):
                part, truth, answer = axes[row, column], read(recorded), read(predicted)
                if read is _turn_deg:
                    answer = truth + (answer - truth + 180) % 360 - 180
                part.plot(times, truth, color=COLORS[1], lw=3, alpha=0.6, label="demonstration")
                part.plot(times, answer, color=COLORS[0], lw=1.3, label="policy")
                if not column:
                    part.set_ylabel(name)
            info = move["info"]
            axes[0, column].set_title(f"{info['task']} {info['kind'].replace('_', ' ')}, seed {info['seed']}")
            axes[-1, column].set_xlabel("time (s)")
        figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2)
        return _done(figure)

    def action_error(self, moves: Sequence[Mapping[str, Any]]) -> Figure:
        """How far the predicted actions are from the recorded ones, by how far they lie ahead."""
        recorded, predicted = (np.concatenate([move[key] for move in moves]) for key in ("recorded", "predicted"))
        real = np.concatenate([move["real"] for move in moves])
        distance = 1e3 * np.linalg.norm((predicted - recorded)[..., POSITION], axis=-1)
        turn = np.stack([_turn_deg(predicted[:, i]) - _turn_deg(recorded[:, i]) for i in range(real.shape[1])], 1)
        turn = np.abs((turn + 180) % 360 - 180)
        ahead = (1 + np.arange(real.shape[1])) / self._config("environment")["policy_rate_hz"]
        figure, axes = plt.subplots(1, 2, figsize=(10, 2.8))
        for part, values, name in zip(axes, (distance, turn), ("Hand position (mm)", "Hand turn (deg)")):
            limits = np.array([np.percentile(v[r], (50, 90)) for v, r in zip(values.T, real.T)])
            for line, label, color in zip(limits.T, ("half of the moments are below", "90% are below"), COLORS):
                part.plot(ahead, line, color=color, lw=2, label=label)
            part.set(title=f"{name}: policy against demonstration", xlabel="time ahead (s)", ylim=(0, None))
        axes[0].legend()
        return _done(figure)

    # Examples

    def _recording(self, name: str) -> tuple[np.ndarray, dict[str, Any], Robot]:
        with np.load(self._folder / "demos" / f"{name}.npz") as file:
            frames, about = file["frames"], json.loads(str(file["about"]))
        return frames, about, Robot(SCENE, about["kinds"])

    def film_strip(self, name: str, times_s: Sequence[float] | None = None, count: int = 5) -> Picture:
        """A recorded scene of `scripts/demo_policy.py`, seen from the front."""
        frames, about, robot = self._recording(name)
        if times_s is None:
            times_s = np.linspace(0, (len(frames) - 1) * FRAME_S, count)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(robot.model, camera)
        camera.distance *= 0.8
        images = []
        with mujoco.Renderer(robot.model, _STRIP_SIZE[1], _STRIP_SIZE[0]) as renderer:
            for time_s in times_s:
                robot.data.qpos[:] = frames[min(round(time_s / FRAME_S), len(frames) - 1)]
                mujoco.mj_forward(robot.model, robot.data)
                renderer.update_scene(robot.data, camera)
                images.append(Image.fromarray(renderer.render()))
        row = about["row"]
        command = " ".join([row["task"], *([row["kind"], "to", row["place"]] if row["kind"] else [])]).replace("_", " ")
        end = "solved" if row["success"] else f"failed, {row['cause']}"
        title = f"{command}, seed {row['seed']}: {end}"
        return Picture(_grid([images], [[f"{time_s:.1f} s" for time_s in times_s]], title, _STRIP_SIZE[0]))

    def wrist_limit(self, name: str, item: str) -> Figure:
        """The angle of `wrist_roll` and the height of an object in a recorded scene."""
        frames, about, robot = self._recording(name)
        model, times = robot.model, np.arange(len(frames)) * FRAME_S
        wrist = np.degrees(frames[:, model.joint("wrist_roll").qposadr[0]])
        height = 1e3 * frames[:, model.joint(f"{item}_free").qposadr[0] + 2]
        limits = np.degrees(robot.arm_limits_rad[ARM_JOINTS.index("wrist_roll")])
        figure, axes = plt.subplots(2, 1, figsize=(10, 3.6), sharex=True)
        axes[0].plot(times, wrist, color=COLORS[0], lw=2)
        for limit in limits:
            axes[0].axhline(limit, color=INK, lw=1.2, ls=":")
        axes[0].set(title=f"wrist_roll (deg), dotted: limits; {about['row']['task']}, seed {about['row']['seed']}")
        axes[0].set_yticks([-180, -90, 0, 90, 180])
        axes[1].plot(times, height - height[0], color=COLORS[1], lw=2)
        axes[1].set(title=f"Height of the {item.replace('_', ' ')} above its start (mm)", xlabel="time (s)")
        return _done(figure)


def _turn_deg(actions: np.ndarray) -> np.ndarray:
    """Turn of the hand about the vertical, from its x axis."""
    axis = actions[:, ROTATION]
    return np.degrees(np.unwrap(np.arctan2(axis[:, 1], axis[:, 0])))


def _words(names: Iterable[str]) -> list[str]:
    return [name.replace("_", " ") for name in names]


def _done(figure: Figure) -> Figure:
    plt.close(figure)  # or the notebook would show it twice
    return figure


def _box(axes: Axes, x: float, y: float, width: float, height: float, text: str, tone: int) -> None:
    fill = ("#f3f3f3", "#d6e6fa", "#fde0cf")[tone]
    shape = FancyBboxPatch((x, y), width, height, "round,pad=0,rounding_size=0.8", facecolor=fill, edgecolor=NEUTRAL)
    axes.add_patch(shape)
    axes.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=8.5)


def _grid(rows: Sequence[Sequence[Image.Image]], texts: Sequence[Sequence[str]], title: str, width: int) -> Image.Image:
    """Images in rows, each with a text above it. All are scaled to `width`, or to the height of the first row."""
    font, bold, gap, line = ImageFont.load_default(12), ImageFont.load_default(14), 6, 18
    heights = [round(row[0].height * width / row[0].width) if row[0].width >= width else row[0].height for row in rows]
    size = (len(rows[0]) * (width + gap) - gap, 24 + sum(heights) + len(rows) * (line + gap))
    sheet = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((0, 2), title, INK, bold)
    top = 24
    for row, words, height in zip(rows, texts, heights):
        for column, (image, text) in enumerate(zip(row, words)):
            left = column * (width + gap)
            draw.text((left, top), text, MUTED, font)
            sheet.paste(image.resize((round(image.width * height / image.height), height)), (left, top + line))
        top += height + line + gap
    return sheet
