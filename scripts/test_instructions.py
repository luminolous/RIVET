"""M6 acceptance test: English sentences, first read without the robot, then carried out by the image policy.

The robot runs every scene twice: with what was read from the sentence, and with the right command as labels. Both
are judged by the right command. All settings are in `configs/instruction_test.yaml`. The test scenes are run once:
every scene is saved as soon as it ends, and a saved scene is never run again. The test starts only if all weights
are the frozen ones and all code, settings and models are committed.
A rehearsal uses validation sentences and validation scenes instead, and no held-back sentence.
Run from any folder:
python scripts/test_instructions.py --rehearse [--count 5] [--jobs 6]
python scripts/test_instructions.py --final --sentences FILE [--jobs 6]
Results go to `outputs/instruction_test/<rehearsal|folder of the config>/`: `reading.csv` with every sentence, `scenes.csv`, one
file per scene and `summary.json`.
"""

from evaluate_policy import prepare  # first, because it limits the threads of the libraries

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import astuple
from pathlib import Path

import numpy as np
import torch

from check_tasks import load_config
from demo_policy import RecordingEnv
from record_dataset import REPOSITORY
from rivet.language import SentenceBook
from rivet.language.keywords import KeywordMatcher
from rivet.language.outside import COLUMNS, count_groups, find_cause, read_table, spread
from rivet.language.reader import load_reader
from rivet.language.training import group_of, mean_share
from rivet.policy.evaluation import run_scene
from rivet.policy.report import success_range
from rivet.tasks import TASKS, Command, load_layout
from test_policy import FROZEN, checkpoint_of, git
from train_policy import RUNS

FOLDER = REPOSITORY / "outputs" / "instruction_test"
METHODS = ("sentence", "labels")
READING_THREADS = 4

_ready = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_state(settings, policy):
    """What is tested: commit, uncommitted files and the checksums of all weights."""
    encoder = REPOSITORY / load_config("reader")["encoder"]["folder"] / "model.safetensors"
    files = {
        "policy": checkpoint_of(policy),
        "reader": RUNS / settings["reader"] / "reader.pt",
        "second_reader": RUNS / settings["second_reader"] / "reader.pt",
        "encoder": encoder,
    }
    changed = git("status", "--porcelain", "--untracked-files=all", "--", *FROZEN, ".gitattributes").splitlines()
    copy = settings["outside"]["file"]  # it appears when the test begins
    changed = [line for line in changed if not line.endswith(copy)]
    return {"commit": git("rev-parse", "HEAD"), "uncommitted": changed} | {n: digest(f) for n, f in files.items()}


def check_frozen(state, settings, policy):
    for name, expected in {**settings["sha256"], "policy": policy["sha256"]}.items():
        if state[name] != expected:
            raise SystemExit(f"the {name} is not the frozen one")
    if load_config("reader")["min_confidence"] != settings["min_confidence"]:
        raise SystemExit("the confidence limit is not the frozen one")


def fetch_outside(settings, source):
    """The content of the outside test set. At the first start it is checked and copied into the repository."""
    copy = REPOSITORY / settings["outside"]["file"]
    path = copy if copy.exists() else source
    if path is None:
        raise SystemExit("--sentences is needed, because the test set is not in the repository yet")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != settings["outside"]["sha256"]:
        raise SystemExit(f"{path} is not the test set that was fixed before")
    if path != copy:
        copy.write_bytes(content)
    return content.decode("utf-8")


def invent_outside(settings, book, reader):
    """A table like the outside test set, from validation sentences. Those that are read wrongly go first."""
    sentences, rows = book.sentences("validation"), []
    wrong = {i.text for i, r in zip(sentences, reader.read([i.text for i in sentences])) if r.command != i.command}
    rng = np.random.default_rng(0)
    for name, count in settings["outside"]["counts"].items():
        group = [sentences[k] for k in rng.permutation(len(sentences)) if group_of(sentences[k].command) == name]
        bad = [i for i in group if i.text in wrong][:1] if name != "tidy" else []
        for i in [*bad, *(i for i in group if i not in bad)][:count]:
            command = i.command or Command("refuse")
            rows.append((len(rows) + 1, i.text, command.task, command.kind or "", command.place or ""))
    return "\n".join(",".join(f'"{value}"' for value in row) for row in [COLUMNS, *rows])


# --- reading -----------------------------------------------------------------------------------------------------


def read_groups(book, outside, part, pairs):
    """All groups of sentences for the reader and the matcher, as name -> (text, right command)."""
    groups = {}
    for i in book.sentences(part):
        groups.setdefault(f"own, {group_of(i.command)}", []).append((i.text, i.command))
    for s in outside:
        groups.setdefault(f"outside, {group_of(s.command)}", []).append((s.text, s.command))
    if part == "held_back":
        groups["function"] = [(i.text, i.command) for i in book.function_sentences()]
    new = [i for i in book.sentences(part) if i.command and (i.command.kind, i.command.place) in pairs]
    return groups, [(i.text, i.command) for i in new]


def test_reading(settings, book, reader, second, matcher, outside, part, folder):
    """Read all sentences with both methods. Returns right and total per method and group, and saves every answer."""
    methods = {"reader": lambda texts: [r.command for r in reader.read(texts)], "keywords": lambda texts: [
        matcher.read(reader.corrected(text)) for text in texts
    ]}
    pairs = [tuple(pair) for pair in book.new_combinations()]
    groups, new = read_groups(book, outside, part, pairs)
    results, table, swaps = {}, [], []
    jobs = [(name, read, groups) for name, read in methods.items()]
    jobs.append(("second reader", lambda texts: [r.command for r in second.read(texts)], {"new combinations": new}))
    for name, read, parts in jobs:
        for group, rows in parts.items():
            answers = read([text for text, _ in rows])
            results.setdefault(name, {})[group] = sum(a == right for a, (_, right) in zip(answers, rows)), len(rows)
            table += [(name, group, t, right, a, a == right) for a, (t, right) in zip(answers, rows)]
        if name in methods:
            contrast = book.contrast_pairs(part)
            both = [read([i.text for i in side]) for side in zip(*contrast)]
            good = [a == p.command and b == q.command for (p, q), a, b in zip(contrast, *both)]
            results[name]["contrast pairs"] = sum(good), len(contrast)
            for (p, q), a, b in zip(contrast, *both):
                swaps += [(name, i.text) for i, x, other in ((p, a, q), (q, b, p)) if x == other.command]
    with (folder / "reading.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("method", "group", "sentence", "right", "read", "is_right"))
        writer.writerows((m, g, t, show(right), show(a), ok) for m, g, t, right, a, ok in table)
    return results, swaps, table


def time_reading(reader, texts):
    """Seconds to read each sentence alone, on a few CPU threads. The first one is included."""
    times = []
    for text in texts:
        begin = time.perf_counter()
        reader.read([text])
        times.append(time.perf_counter() - begin)
    return times


def show(command):
    return " ".join(filter(None, astuple(command))) if command else "refuse"


def report_reading(results, swaps, table, times):
    print(f"{'read completely right':<28}{'reader':>14}{'keywords':>14}")
    for group in results["reader"]:
        cells = ("{}/{}".format(*results[name][group]) for name in ("reader", "keywords"))
        print(f"{group:<28}" + "".join(f"{cell:>14}" for cell in cells))
    print("second reader, new combinations: {} of {}".format(*results["second reader"]["new combinations"]))
    for name, text in swaps:
        print(f"    swapped by {name}: {text}")
    print("mistakes of the reader:")
    for name, group, text, right, answer, is_right in table:
        if name == "reader" and not is_right:
            print(f"    {group}: {text!r} is {show(right)}, read as {show(answer)}")
    print(f"time for one sentence: {1e3 * np.median(times):.0f} ms, at most {1e3 * max(times):.0f} ms\n", flush=True)


# --- robot -------------------------------------------------------------------------------------------------------


def file_of(folder, method, task, seed):
    return folder / "scenes" / f"{method}_{task}_{seed}.json"


def run(job):
    """Run one scene and save it. The table row is written last and marks the scene as done."""
    global _ready
    folder, policy_settings, method, task, seed, sentence, understood = job
    intended = sentence.command
    told = understood if method == "sentence" else intended
    row = {"method": method, "seed": seed, "task": task, "sentence_id": sentence.number, "sentence": sentence.text}
    row |= {"intended": show(intended), "told": show(told), "success": False, "steps": 0, "details": ""}
    path = file_of(folder, method, task, seed)
    motion_cause = ""
    if told is not None:  # otherwise the robot does not move
        if _ready is None:
            execution = load_config(policy_settings["config"])["execution"]
            _ready = prepare(checkpoint_of(policy_settings), execution, RecordingEnv)
        env, policy = _ready
        result = run_scene(env, policy, seed, task, command=intended, told=told)
        row |= {name: result["row"][name] for name in ("success", "steps", "details")}
        motion_cause = result["row"]["cause"]
        about = {"row": result["row"], "kinds": dict(env.scene.kinds), "events": env.events}
        frames = np.stack(env.frames)
        np.savez_compressed(path.with_suffix(".npz"), frames=frames, about=json.dumps(about, default=to_plain))
    row["cause"] = "" if row["success"] else find_cause(intended, told, motion_cause)
    row["motion_cause"] = motion_cause
    draft = path.with_suffix(".part")
    draft.write_text(json.dumps(row, default=to_plain), encoding="utf-8")
    draft.replace(path)


def to_plain(value):
    return value.item()


def run_scenes(folder, policy_settings, outside, readings, first, count, jobs):
    """Run what is missing. Returns all rows."""
    given = {task: spread(outside, task, count) for task in TASKS}
    # Tidy takes longest, so it goes first.
    scenes = [(m, task, first + i, given[task][i]) for task in TASKS[::-1] for i in range(count) for m in METHODS]
    missing = [scene for scene in scenes if not file_of(folder, *scene[:3]).exists()]
    print(f"{len(scenes)} runs from seed {first}, {len(scenes) - len(missing)} already saved", flush=True)
    started, errors = time.monotonic(), []
    with ProcessPoolExecutor(jobs) as pool:
        waiting = {
            pool.submit(run, (folder, policy_settings, *scene, readings[scene[3].number])): scene for scene in missing
        }
        for number, job in enumerate(as_completed(waiting), 1):
            if job.exception() is not None:
                errors.append(f"{waiting[job][:3]}: {job.exception()!r}")
            if number % 50 == 0:
                print(f"{number} of {len(missing)} done after {time.monotonic() - started:.0f} s", flush=True)
    if errors:
        print("\n".join(errors))
        raise SystemExit(f"{len(errors)} runs broke off without a result; nothing is reported")
    rows = [json.loads(file_of(folder, *scene[:3]).read_text(encoding="utf-8")) for scene in scenes]
    with (folder / "scenes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows):
    """Success and causes per method and task."""
    summary = {}
    for method in METHODS:
        for task in TASKS:
            group = [row for row in rows if (row["method"], row["task"]) == (method, task)]
            solved = sum(row["success"] for row in group)
            summary.setdefault(method, {})[task] = {
                "solved": solved,
                "scenes": len(group),
                "range": success_range(solved, len(group)),
                "refused": sum(row["told"] == "refuse" for row in group),
                "wrong_command": sum(row["told"] not in ("refuse", row["intended"]) for row in group),
                "causes": dict(Counter(row["cause"] for row in group if not row["success"])),
            }
    return summary


def report_scenes(summary, rows):
    print(f"\n{'told by':<10}{'task':<7}{'solved':>9}{'95% range':>12}{'refused':>9}{'misread':>9}")
    for method, tasks in summary.items():
        for task, r in tasks.items():
            low, high = r["range"]
            solved, spread_text = f"{r['solved']}/{r['scenes']}", f"{100 * low:.0f}-{100 * high:.0f}%"
            print(f"{method:<10}{task:<7}{solved:>9}{spread_text:>12}{r['refused']:>9}{r['wrong_command']:>9}")
    for row in rows:
        if not row["success"]:
            print(f"    {row['method']} {row['intended']} {row['seed']}: {row['cause']} ({row['details']})")


def check(settings, reading, times, summary, rows):
    """All acceptance criteria with their results, as text -> whether it is met."""
    limits, reader = settings["limits"], reading["reader"]
    own = mean_share({task: reader[f"own, {task}"] for task in TASKS})
    good, total = reader["contrast pairs"]
    commands = [value for group, value in reader.items() if group.startswith("outside") and "refuse" not in group]
    right, asked = np.sum(commands, axis=0)
    refused, wrong_ones = reader["outside, refuse"]
    checks = {
        f"own unseen sentences {own:.1%}, at least {limits['held_back']:.0%}": own >= limits["held_back"],
        f"contrast pairs {good}/{total}": good >= limits["contrast_pairs"] * total,
        f"outside commands {right}/{asked}, at least {limits['outside_commands']}": right >= limits["outside_commands"],
        f"outside refused {refused}/{wrong_ones}, at least {limits['outside_refused']}": (
            refused >= limits["outside_refused"]
        ),
        f"reading takes at most {max(times):.2f} s": max(times) < limits["reading_time_s"],
    }
    told, labels = summary["sentence"], summary["labels"]
    for task, share in limits["solved"].items():
        r = told[task]
        checks[f"{task} {r['solved']}/{r['scenes']}, at least {share:.0%}"] = r["solved"] >= share * r["scenes"]
    loss, scenes = labels["tidy"]["solved"] - told["tidy"]["solved"], told["tidy"]["scenes"]
    checks[f"tidy loses {loss} scenes against labels"] = loss <= limits["tidy_loss"] * scenes
    for task, share in limits["wrong_command"].items():
        r = told[task]
        checks[f"{task}: {r['wrong_command']} scenes with another command"] = r["wrong_command"] <= share * r["scenes"]
    checks["every failure has a cause"] = all(row["cause"] for row in rows if not row["success"])
    return {text: bool(passed) for text, passed in checks.items()}


def main():
    parser = argparse.ArgumentParser(description="M6 acceptance test")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--rehearse", action="store_true", help="try the script on validation sentences and scenes")
    which.add_argument("--final", action="store_true", help="run the test, once")
    parser.add_argument("--sentences", type=Path, help="the outside test set, until it is in the repository")
    parser.add_argument("--count", type=int, default=5, help="scenes per task of a rehearsal")
    parser.add_argument("--jobs", type=int, default=6, help="processes; each needs about 1 GB of memory")
    args = parser.parse_args()
    settings, policy = load_config("instruction_test"), load_config("final_test")
    state = frozen_state(settings, policy)
    check_frozen(state, settings, policy)
    if args.final and not settings["outside"]["sha256"]:
        raise SystemExit("configs/instruction_test.yaml has no checksum of the outside sentences yet")
    if args.final and state["uncommitted"]:
        raise SystemExit("commit these files first:\n" + "\n".join(state["uncommitted"]))
    folder = FOLDER / (settings["folder"] if args.final else "rehearsal")
    note = folder / "frozen.json"
    if args.final and note.exists() and json.loads(note.read_text(encoding="utf-8")) != state:
        raise SystemExit(f"the test began with another state, see {note}")

    started = time.monotonic()
    torch.set_num_threads(READING_THREADS)
    config, language, layout = load_config("reader"), load_config("language"), load_layout(load_config("tasks"))
    book, matcher = SentenceBook(language, layout), KeywordMatcher(config["keywords"], language, layout)
    reader, second = (
        load_reader(RUNS / settings[name] / "reader.pt", config, REPOSITORY, layout)
        for name in ("reader", "second_reader")
    )
    text = fetch_outside(settings, args.sentences) if args.final else invent_outside(settings, book, reader)
    outside = read_table(text, language, layout)
    if count_groups(outside) != settings["outside"]["counts"]:
        raise SystemExit(f"the test set has {count_groups(outside)} sentences")
    (folder / "scenes").mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(state, indent=2), encoding="utf-8")

    times = time_reading(reader, [s.text for s in outside])
    part = "held_back" if args.final else "validation"
    reading, swaps, table = test_reading(settings, book, reader, second, matcher, outside, part, folder)
    report_reading(reading, swaps, table, times)

    readings = {s.number: r.command for s, r in zip(outside, reader.read([s.text for s in outside]))}
    first, count = settings["first_seed"], settings["scenes"]
    if args.rehearse:
        first, count = settings["rehearsal_first_seed"], args.count
    rows = run_scenes(folder, policy, outside, readings, first, count, args.jobs)
    summary = summarize(rows)
    report_scenes(summary, rows)
    checks = check(settings, reading, times, summary, rows)
    print()
    for text, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {text}")
    result = {"frozen": state, "reading": reading, "swaps": swaps, "scenes": summary, "checks": checks}
    result["reading_time_s"] = {"median": float(np.median(times)), "max": max(times)}
    (folder / "summary.json").write_text(json.dumps(result, indent=2, default=to_plain), encoding="utf-8")
    print(f"finished in {(time.monotonic() - started) / 60:.0f} min; saved to {folder}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
