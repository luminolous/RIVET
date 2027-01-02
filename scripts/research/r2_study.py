"""What all scripts of study R2 share: its config, names and folders, and the state of its trainings.

The plan is docs/research/R2_speeds_good_sight.md.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import json
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

import study as first_study
from study import REPOSITORY, RESULTS, _git, _sha256, load_config

ROOT = RESULTS / "r2"
SIGHTS = ("exact", "finders")
# Exit codes of Windows for a process that was ended from outside: killed, Ctrl+C, log-off, shut-down.
ENDED_FROM_OUTSIDE = (1, 0xC000013A, 0x40010004, 0xC0000142)
LOCK_TRIES = 15  # Windows needs a moment to let go of the file of a process that was killed


@cache
def _settings() -> dict[str, Any]:
    return load_config("research/r2")


def settings() -> dict[str, Any]:
    """The content of `configs/research/r2.yaml`."""
    return copy.deepcopy(_settings())


def results(*parts: str, trial: bool = False) -> Path:
    """A folder in `outputs/research/r2/`. Trials have their own place in it."""
    return first_study.results_folder(*parts, trial=trial, root=ROOT)


def unused_seeds(entry: Mapping[str, Any]) -> range:
    """The seeds of a set of scenes. Raises ValueError if one of them was used before, except for trials."""
    seeds = range(entry["first_seed"], entry["first_seed"] + entry["count"])
    for first, last in settings()["used_seeds"]:
        if seeds.start <= last and first < seeds.stop:
            raise ValueError(f"scenes {seeds.start} to {seeds.stop - 1} overlap the used ones {first} to {last}")
    return seeds


def run_name(sight: str, use_speeds: bool, seed: int, joint_noise_rad: float = 0.0) -> str:
    end = "_joint_noise" if joint_noise_rad else ""
    return f"{sight}_{'speeds' if use_speeds else 'no_speeds'}_seed_{seed}{end}"


def policy_config(sight: str, use_speeds: bool, seed: int, joint_noise_rad: float = 0.0) -> dict[str, Any]:
    """The full configuration of one training."""
    whole = settings()
    config, added = whole["policy"], whole["sights"][sight]
    if "estimate_noise" in added:
        config["training"]["estimate_noise"] = added.pop("estimate_noise")
    config |= added
    config["use_speeds"] = use_speeds
    config["training"] |= {"seed": seed, "joint_noise_rad": joint_noise_rad}
    if config["exact_poses"]:
        config["sight"] = {"error_m": 0.0, **whole["sight"]}  # StudyTrainer of R1 reads it
    return config


def write_provenance(folder: Path, files: Sequence[Path], **details: Any) -> None:
    """Store what made the results in a folder: commit, config and hashes of the files they are made from."""
    content = {
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "study": settings(),
        "files": {path.relative_to(REPOSITORY).as_posix(): _sha256(path) for path in files},
        **details,
    }
    (folder / "provenance.json").write_text(json.dumps(content, indent=2), encoding="utf-8")


@contextlib.contextmanager
def whole_folder(target: Path) -> Iterator[Path]:
    """A folder that gets its name only once it is complete, so that an interrupted run does not count."""
    if target.exists():
        raise SystemExit(f"{target} exists already; results are never overwritten")
    part = target.with_name(f"{target.name}_unfinished")
    part.mkdir(parents=True, exist_ok=True)
    yield part
    part.rename(target)


@contextlib.contextmanager
def quiet(log: Path) -> Iterator[None]:
    """Send everything that is printed to a file. Nobody reads it before the analysis."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as file, contextlib.redirect_stdout(file):
        yield


@contextlib.contextmanager
def held(lock: Path, name: str) -> Iterator[None]:
    """Let only one process at a time do something. The system lets go if the process dies."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as file:
        for tries_left in reversed(range(LOCK_TRIES)):
            try:
                _lock(file)
                break
            except OSError:
                if not tries_left:
                    raise SystemExit(f"{name} is running in another process") from None
                time.sleep(0.2)
        try:
            yield
        finally:
            _unlock(file)


class TrainingState:
    """Whether a training has begun, ended, failed or was broken off. Plan: Section 5.

    A failure of the training itself counts; an interruption from outside does not. Both are noted in
    `broken_trainings.csv`, and their folders are renamed, never deleted.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.name = f"{folder.parent.name}/{folder.name}"
        place = folder.parent.parent / "states" / folder.parent.name
        place.mkdir(parents=True, exist_ok=True)
        self._file, self._lock = place / f"{folder.name}.json", place / f"{folder.name}.lock"
        self._list = place.parent / "broken_trainings.csv"

    def read(self) -> str:
        """`new`, `running`, `failed` or `finished`. A training that was broken off still says `running`."""
        return self._content()["state"] if self._file.exists() else "new"

    def _content(self) -> dict[str, str]:
        try:
            return json.loads(self._file.read_text(encoding="utf-8"))
        except ValueError:
            # Damaged when the power went off. A failure or an end of the training would be whole.
            return {"state": "running", "reason": "", "time": "unknown"}

    def _write(self, state: str, reason: str = "") -> None:
        content = {"state": state, "reason": reason, "time": datetime.now().isoformat()}
        new = self._file.with_suffix(".new")
        with new.open("w", encoding="utf-8") as file:
            json.dump(content, file)
            file.flush()
            os.fsync(file.fileno())
        new.replace(self._file)

    def broken(self, kind: str | None = None) -> list[dict[str, str]]:
        """What is noted about this training. `kind` is `failed` or `interrupted`."""
        rows = read_broken_trainings(self._list)
        return [row for row in rows if row["training"] == self.name and kind in (None, row["kind"])]

    def _put_aside(self, kind: str, reason: str) -> None:
        moved = ""
        if self.folder.exists():
            number = 1
            while (target := self.folder.with_name(f"{self.folder.name}_{kind}_{number}")).exists():
                number += 1
            self.folder.rename(target)
            moved = target.name
        since = self._content()["time"]
        # The computer may have gone off after the note and before the state was removed.
        if since == "unknown" or all(row["state_since"] != since for row in self.broken()):
            is_new = not self._list.exists()
            with self._list.open("a", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                if is_new:
                    writer.writerow(["noted", "training", "kind", "reason", "folder", "state_since"])
                writer.writerow([datetime.now().isoformat(timespec="seconds"), self.name, kind, reason, moved, since])
        self._file.unlink()

    def note_exit(self, code: int) -> None:
        """Call when the process has ended. Recognises a crash that left no time to write anything."""
        code &= 0xFFFFFFFF
        if self.read() == "running" and code not in ENDED_FROM_OUTSIDE:
            self._write("failed", f"the process crashed with exit code {code:#x}")

    def settle(self) -> bool:
        """Put a broken training aside. Returns whether the training still has to be done.

        Raises SystemExit if it is running now, or if it has failed too often.
        """
        with self.held():
            state = self.read()
            if state == "failed":
                self._put_aside("failed", self._content()["reason"])
            elif state == "running":
                self._put_aside("interrupted", "no process held it any more")
            elif state == "new" and self.folder.exists():
                raise SystemExit(f"{self.folder} exists, but nothing is noted about it")
        failures = len(self.broken("failed"))
        if state != "finished" and failures >= settings()["checks"]["failures"]:
            raise SystemExit(f"{self.name} failed {failures} times; the study stops")
        return state != "finished"

    def held(self) -> contextlib.AbstractContextManager[None]:
        """Hold the policy, so that no other process trains or evaluates it."""
        return held(self._lock, self.name)

    @contextlib.contextmanager
    def running(self) -> Iterator[None]:
        """Around a training. An error of the program marks it as failed; Ctrl+C does not."""
        with self.held():
            if self.read() != "new":
                raise SystemExit(f"{self.name} was begun by another process")
            self._write("running")
            try:
                yield
            except (Exception, SystemExit) as error:
                self._write("failed", f"{type(error).__name__}: {error}")
                raise
            self._write("finished")


if os.name == "nt":
    import msvcrt

    def _lock(file: Any) -> None:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(file: Any) -> None:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(file: Any) -> None:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(file: Any) -> None:
        fcntl.flock(file, fcntl.LOCK_UN)


def read_broken_trainings(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main_policies() -> list[tuple[str, bool, int]]:
    """The 28 policies as (sight, use_speeds, seed). The two of a pair follow each other."""
    return [(sight, speeds, seed) for seed, sight, speeds in product(settings()["seeds"], SIGHTS, (False, True))]


def check_policies(joint_noise_rad: float) -> list[tuple[str, bool, int]]:
    """The policies of the technical check. Exact places are checked only if there is a joint error."""
    seed = settings()["checks"]["technical_seed"]
    return [(sight, speeds, seed) for sight in (SIGHTS if joint_noise_rad else ("finders",)) for speeds in (False, True)]


def decided_joint_noise() -> float:
    """The joint error of the main trainings, by the verdicts of the technical check. Plan: Section 5."""
    fallback = settings()["checks"]["fallback_joint_noise_rad"]
    for noise in (0.0, fallback):
        path = results(check_part(noise)) / "verdict" / "verdict.json"
        if not path.exists():
            raise SystemExit(f"the technical check with a joint error of {noise} rad is missing")
        verdict = json.loads(path.read_text(encoding="utf-8"))
        if verdict["next"] == "go on":
            return noise
        if verdict["next"] == "stop":
            raise SystemExit("the technical check stopped the study")
    raise AssertionError("the last check says go on or stop")


def check_part(joint_noise_rad: float) -> str:
    return "check_joint_noise" if joint_noise_rad else "check"
