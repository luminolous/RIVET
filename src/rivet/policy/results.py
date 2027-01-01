"""Fills the tables of `docs/results.md` from the saved results of all tests, and draws its pictures.

Needs Matplotlib and Pillow, which come with the `plot` extra.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

from rivet.envs.bench_env import SCENE
from rivet.policy.report import COLORS, FRAME_S, INK, MUTED, STYLE, success_range
from rivet.sim import Robot
from rivet.tasks import TASKS

LANGUAGE_TESTS = ("test", "second_test", "third_test")
AUTHORS = ("Gemini", "Claude Opus 5.5", "ChatGPT")
_PICTURE_SIZE = (400, 260)
_TIPPED = "tipped over or fell"


def of(solved: int, total: int) -> str:
    """`98 of 100`."""
    return f"{solved} of {total}"


def spread(solved: int, total: int) -> str:
    """The success rates that fit a result, such as `93 to 99%`."""
    low, high = success_range(solved, total)
    return f"{100 * low:.0f} to {100 * high:.0f}%"


def table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """A table in Markdown."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def read_checks(text: str) -> dict[str, list[float]]:
    """The numbers behind each check that `scripts/test_motion.py` printed, by the name of the check."""
    found = {}
    for line in text.splitlines():
        match = re.match(r"(?:PASS|FAIL)?\s+(\D+?)\s{2,}(.*)", line)
        if match:
            found[match[1]] = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", match[2])]
    return found


def read_groups(text: str) -> dict[str, list[str]]:
    """The table that `scripts/test_grasping.py` or `test_tasks.py` printed: the cells of each row by its name."""
    found = {}
    for line in text.splitlines():
        match = re.match(r"(\S.*?)\s{2,}(\d+/\d+.*)", line)
        if match and match[1] not in ("succeeded", "placed"):  # those are sums
            found[match[1]] = match[2].split()
    return found


def count_causes(groups: Iterable[Mapping[str, Any]]) -> Counter[str]:
    """Failed scenes by cause, added up over several results of one task."""
    causes: Counter[str] = Counter()
    for group in groups:
        causes.update(group["causes"])
    return causes


class ResultsPage:
    """Reads the results below `outputs/` and builds the page and its pictures."""

    def __init__(self, repository: Path) -> None:
        self._outputs = repository / "outputs"
        self.final = self._summary("final_test/test")
        self.language = [self._summary(f"instruction_test/{name}") for name in LANGUAGE_TESTS]
        self.new = self._summary("new_objects/test")

    def _summary(self, folder: str) -> dict[str, Any]:
        return json.loads((self._outputs / folder / "summary.json").read_text(encoding="utf-8"))

    def _text(self, name: str) -> str:
        return (self._outputs / "controller_tests" / f"{name}.txt").read_text(encoding="utf-8-sig")

    def _policy_results(self, task: str) -> list[Mapping[str, Any]]:
        """The same frozen policy, told the right command, in four sets of new scenes."""
        return [self.final["methods"]["policy"][task], *(s["scenes"]["labels"][task] for s in self.language)]

    # Tables

    def motion_table(self) -> str:
        checks = read_checks(self._text("motion"))
        reached, total = checks["reached without collision"][:2]
        error_mm, error_deg = checks["final hand error"]
        rows = [
            ["Targets reached without collision", of(int(reached), int(total)), "95%"],
            ["Largest final hand error", f"{error_mm:.3f} mm, {error_deg:.3f}°", "2 mm, 1°"],
            ["Largest distance from the straight line", f"{checks['distance from the line'][0]:.2f} mm", "2 mm"],
            ["Highest joint speed, share of the design limit", f"{checks['joint speed'][0]:.0f}%", "100%"],
        ]
        return table(["Motion on an empty bench", "Result", "Goal"], rows)

    def grasp_table(self) -> str:
        rows = []
        for name, note in (("grasping", ""), ("grasping_held_back", ", held back")):
            for kind, cells in read_groups(self._text(name)).items():
                name_shown = kind.replace("pcb", "circuit_board").replace("_", " ").capitalize() + note
                rows.append([name_shown, cells[0].replace("/", " of "), cells[2]])
        return table(["Object", "Placed", "Largest distance from the goal (mm)"], rows)

    def task_table(self) -> str:
        rows = [
            [name.capitalize(), cells[0].replace("/", " of "), f"{float(cells[5]):.0f} s"]
            for name, cells in read_groups(self._text("tasks")).items()
        ]
        return table(["Task", "Scenes solved", "Mean time"], rows)

    def _scenes(self, method: str) -> dict[tuple[str, str], dict[str, str]]:
        path = self._outputs / "final_test" / "test" / f"{method}.csv"
        with path.open(encoding="utf-8", newline="") as file:
            return {(row["task"], row["seed"]): row for row in csv.DictReader(file)}

    def times_per_object(self, task: str, rate_hz: float = 10.0) -> tuple[float, float]:
        """Seconds for each named object, policy and controller, in the scenes that both solved."""
        policy, controller = self._scenes("policy"), self._scenes("controller")
        both = [
            (row, controller[key]) for key, row in policy.items()
            if key[0] == task and row["success"] == controller[key]["success"] == "True"
        ]
        objects = sum(int(ours["named"]) for ours, _ in both)
        ours_s, theirs_s = (sum(int(pair[i]["steps"]) for pair in both) / rate_hz / objects for i in (0, 1))
        return ours_s, theirs_s

    def comparison_table(self) -> str:
        policy, controller = self.final["methods"]["policy"], self.final["methods"]["controller"]
        rows = []
        for task in TASKS:
            ours, theirs, times = policy[task], controller[task], self.times_per_object(task)
            rows.append([
                task.capitalize(), f"**{of(ours['solved'], ours['scenes'])}**", f"{100 * ours['target']:.0f}%",
                spread(ours["solved"], ours["scenes"]), of(theirs["solved"], theirs["scenes"]),
                f"{times[0]:.1f} / {times[1]:.1f} s", f"{ours['jerk_99']:.0f} / {theirs['jerk_99']:.0f}",
            ])
        header = ["Task", "Policy", "Goal", "95% range", "Controller", "Time per object", "Joint jerk (rad/s³)"]
        return table(header, rows)

    def repeated_table(self) -> str:
        rows = []
        for task in TASKS:
            results = self._policy_results(task)
            solved, scenes = (sum(r[key] for r in results) for key in ("solved", "scenes"))
            cells = [str(r["solved"]) for r in results]
            rows.append([task.capitalize(), *cells, f"**{of(solved, scenes)}**", spread(solved, scenes)])
        header = ["Task", "Policy test", *(f"Language test {i}" for i in (1, 2, 3)), "Together", "95% range"]
        return table(header, rows)

    def cause_table(self) -> str:
        causes = {task: count_causes(self._policy_results(task)) for task in TASKS}
        names = sorted(set().union(*causes.values()), key=lambda name: -sum(c[name] for c in causes.values()))
        rows = [[name.capitalize(), *(causes[task][name] for task in TASKS)] for name in names]
        rows.append(["**All failures**", *(f"**{sum(causes[task].values())}**" for task in TASKS)])
        scenes = sum(r["scenes"] for r in self._policy_results(TASKS[0]))
        return table([f"Cause, {scenes} scenes per task", *(task.capitalize() for task in TASKS)], rows)

    def language_table(self) -> str:
        """All limits of the three language tests. A missed one is bold."""
        rows: list[list[str]] = []
        names = [
            "Sentences by another AI: commands read right", "Sentences by another AI: refused as they should be",
            "Own new wordings read right, mean of the tasks", "Pairs that differ in one word, both right",
            *(f"{task.capitalize()} solved, by sentence / by label" for task in TASKS),
            "Scenes with another command than meant, fetch / sort",
        ]
        for summary in self.language:
            read, scenes, met = summary["reading"]["reader"], summary["scenes"], list(summary["checks"].values())
            right, asked = np.sum([read[f"outside, {task}"] for task in TASKS], axis=0)
            own = np.mean([read[f"own, {task}"][0] / read[f"own, {task}"][1] for task in TASKS])
            solved = {task: (scenes["sentence"][task], scenes["labels"][task]) for task in TASKS}
            # The order of the checks is that of `scripts/test_instructions.py`.
            held_back, pairs, commands, refused, _, fetch, sort, tidy, loss, other_fetch, other_sort, _ = met
            cells = [
                (of(right, asked), commands), (of(*read["outside, refuse"]), refused), (f"{100 * own:.1f}%", held_back),
                (of(*read["contrast pairs"]), pairs),
                *(
                    (f"{told['solved']} / {label['solved']}", good)
                    for (told, label), good in zip(solved.values(), (fetch, sort, tidy and loss))
                ),
                (" / ".join(str(solved[t][0]["wrong_command"]) for t in ("fetch", "sort")), other_fetch and other_sort),
            ]
            rows.append([text if good else f"**{text}**" for text, good in cells])
        limits = ["95%", "90%", "95%", "95%", "90", "80", "70, and at most 5 below the label", "5 each"]
        header = ["", *(f"Test {i} ({author})" for i, author in enumerate(AUTHORS, 1)), "Limit"]
        return table(header, zip(names, *rows, limits))

    def keyword_table(self) -> str:
        reading = self.language[-1]["reading"]
        names = {
            "outside, fetch": "Sentences by another AI, fetch", "outside, sort": "Sentences by another AI, sort",
            "outside, tidy": "Sentences by another AI, tidy", "outside, refuse": "Sentences by another AI, to refuse",
            "own, fetch": "Own new wordings, fetch", "own, sort": "Own new wordings, sort",
            "own, tidy": "Own new wordings, tidy", "own, tidy one kind": "Own new wordings, tidy one kind",
            "own, refuse": "Own new wordings, to refuse", "contrast pairs": "Pairs that differ in one word",
            "function": "What an object is for, instead of its name",
        }
        rows = [[text, of(*reading["reader"][k]), of(*reading["keywords"][k])] for k, text in names.items()]
        unseen = of(*reading["second reader"]["new combinations"])
        rows.append(["Object and bin never seen together (second reader)", unseen, ""])
        return table(["Third test", "Reader", "Keyword matcher"], rows)

    def new_object_table(self) -> str:
        policy, controller, known = (self.new["methods"][k] for k in ("policy", "controller", "policy, known object"))
        rows = []
        for kind, told in self.new["pairs"].items():
            new = policy[kind]
            others = (of(group[kind]["solved"], group[kind]["scenes"]) for group in (controller, known))
            solved = f"**{of(new['solved'], new['scenes'])}**"
            rows.append([kind.replace("_", " ").capitalize(), told, solved, new["found"], *others])
        header = ["New object", "Policy is told", "Policy", "Found", "Controller", "Policy, known object"]
        return table(header, rows)

    def missed_table(self) -> str:
        """Every check that a test missed, as a list."""
        lines = [
            f"- Language test {i}: {text}"
            for i, summary in enumerate(self.language, 1) for text, met in summary["checks"].items() if not met
        ]
        lines += [f"- Policy test: {text}" for text, met in self.final["checks"].items() if not met]
        return "\n".join(lines)

    # Pictures

    def success_chart(self) -> Figure:
        """Solved scenes of the frozen policy in four tests, with the 95% range."""
        plt.rcParams.update(STYLE)
        figure, axes = plt.subplots(figsize=(8, 3.6))
        labels = ["policy test", "language test 1", "language test 2", "language test 3"]
        ticks, row = [], 0
        for task in TASKS:
            goal = 100 * self.final["methods"]["policy"][task]["target"]
            axes.plot([goal, goal], [row - 0.5, row + len(labels) - 0.5], color=INK, lw=1.2, ls=":")
            axes.text(40.5, row - 0.75, task.capitalize(), fontsize=10, fontweight="bold", va="center")
            for label, result in zip(labels, self._policy_results(task)):
                share = 100 * result["solved"] / result["scenes"]
                low, high = (100 * value for value in success_range(result["solved"], result["scenes"]))
                axes.plot([low, high], [row, row], color=COLORS[0], lw=2, solid_capstyle="round")
                axes.plot(share, row, "o", color=COLORS[0], ms=8, mec="white", mew=1.5)
                axes.text(101.5, row, f"{share:.0f}", va="center", color=INK)
                ticks.append((row, label))
                row += 1
            row += 1
        axes.set_yticks(*zip(*ticks))
        axes.set(xlim=(40, 105), ylim=(row - 1.2, -1.3), xlabel="solved scenes of 100; line: 95% range; dotted: goal")
        axes.set_xticks(range(40, 101, 10))
        axes.grid(axis="y", visible=False)
        plt.close(figure)
        return figure

    def first_failure(self, folder: str, method: str, task: str, cause: str) -> Path:
        """The recording of the first scene that failed with a cause."""
        for path in sorted((self._outputs / folder / "scenes").glob(f"{method}_{task}_*.json")):
            if json.loads(path.read_text(encoding="utf-8"))["cause"] == cause:
                return path.with_suffix(".npz")
        raise ValueError(f"no {task} scene in {folder} failed with {cause!r}")

    def strip(self, path: Path, count: int = 4) -> Image.Image:
        """The course of a failed scene in a few pictures: around the accident, or from begin to end."""
        with np.load(path) as file:
            frames, about = file["frames"], json.loads(str(file["about"]))
        row, end_s = about["row"], (len(frames) - 1) * FRAME_S
        if row["cause"] == "collision":
            hit_s = about["events"][0][0]
            times_s = [max(0.0, hit_s - 1.5), hit_s, min(end_s, hit_s + 1.0), end_s]
        elif row["cause"] in (_TIPPED, "wrong object"):
            times_s = list(np.linspace(max(0.0, end_s - 4.0), end_s, count))
        else:
            times_s = list(np.linspace(0.0, end_s, count))
        robot, (width, height) = Robot(SCENE, about["kinds"]), _PICTURE_SIZE
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.0, 0.27, 0.12]
        camera.distance, camera.azimuth, camera.elevation = 1.2, -90, -40
        gap, line = 6, 20
        sheet = Image.new("RGB", (count * (width + gap) - gap, height + line), "white")
        draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(14)
        with mujoco.Renderer(robot.model, height, width) as renderer:
            for column, time_s in enumerate(times_s):
                robot.data.qpos[:] = frames[min(round(time_s / FRAME_S), len(frames) - 1)]
                mujoco.mj_forward(robot.model, robot.data)
                renderer.update_scene(robot.data, camera)
                left = column * (width + gap)
                draw.text((left, 1), f"{time_s:.1f} s", MUTED, font)
                sheet.paste(Image.fromarray(renderer.render()), (left, line))
        return sheet

    def examples(self) -> dict[str, Path]:
        """Recordings for the page by the name of their picture. Always the first scene of its kind."""
        second = f"instruction_test/{LANGUAGE_TESTS[1]}"
        return {
            "failure_collision": self.first_failure("final_test/test", "policy", "tidy", "collision"),
            "failure_tipped": self.first_failure("final_test/test", "policy", "sort", _TIPPED),
            "failure_timeout": self.first_failure("final_test/test", "policy", "tidy", "not placed"),
            "failure_misread": self.first_failure(second, "sentence", "fetch", "sentence misread"),
            "failure_new_object": self.first_failure("new_objects/test", "policy", "marker_pen", "not picked up"),
        }

    def facts(self) -> dict[str, str]:
        """Single numbers that the text of the page mentions. A test compares them."""
        final, third = self.final, self.language[-1]
        second = self._outputs / "instruction_test" / LANGUAGE_TESTS[1] / "scenes.csv"
        with second.open(encoding="utf-8", newline="") as file:
            misread = next(
                row for row in csv.DictReader(file)
                if (row["method"], row["task"], row["cause"]) == ("sentence", "fetch", "sentence misread")
            )
        step, slowest = (1e3 * value for value in final["times_s"]["step"])
        new = self.new["methods"]["policy"]
        never = [kind.replace("_", " ") for kind, r in new.items() if not r["found"]]
        return {
            "step_ms": f"{step:.0f}", "slowest_ms": f"{slowest:.0f}",
            "read_ms": f"{1e3 * third['reading_time_s']['median']:.0f}",
            "slowest_read_ms": f"{1e3 * third['reading_time_s']['max']:.0f}", "met": str(sum(third["checks"].values())),
            "checks": str(len(third["checks"])), "misread": misread["sentence"],
            "misread_kind": misread["told"].split()[1].replace("_", " "),
            "never_found": " or the ".join(never), "commit_policy": final["frozen"]["commit"][:7],
            "commits_language": "{}, {} and {}".format(*(s["frozen"]["commit"][:7] for s in self.language)),
            "commit_new": self.new["frozen"]["commit"][:7],
        }

    def refresh(self, text: str) -> str:
        """Put the present numbers into every table of a page. `<!-- table: NAME -->` stands above each of them."""

        def fill(match: re.Match[str]) -> str:
            return f"{match[1]}\n\n{getattr(self, match[2] + '_table')()}\n"

        return re.sub(r"(<!-- table: (\w+) -->)\n(?:\n(?:[|-].*\n)+)?", fill, text)
