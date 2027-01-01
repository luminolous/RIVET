"""What all scripts of the pilot study R1 share: its config, its rules for runs, and where results go."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))  # the released scripts, which are not a package

from check_tasks import load_config

DATA = REPOSITORY / "outputs" / "dataset"
RESULTS = REPOSITORY / "outputs" / "research"


@cache
def _study() -> dict[str, Any]:
    return load_config("research/r1")


def study() -> dict[str, Any]:
    """The content of `configs/research/r1.yaml`."""
    return copy.deepcopy(_study())


def _git(*arguments: str) -> str:
    done = subprocess.run(["git", *arguments], cwd=REPOSITORY, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def check_repository(trial: bool, branch: str | None = None, changes: str | None = None) -> None:
    """Stop on the wrong branch, and on changes that are not committed. A trial may have such changes.

    `branch` and `changes` replace the answers of git, for tests.
    """
    branch = _git("branch", "--show-current") if branch is None else branch
    if branch != study()["branch"]:
        raise SystemExit(f"the active branch is {branch!r}, not {study()['branch']!r}")
    changes = _git("status", "--porcelain") if changes is None else changes
    if changes and not trial:
        raise SystemExit(f"commit these changes first:\n{changes}")


def results_folder(*parts: str, trial: bool = False, root: Path = RESULTS) -> Path:
    """A folder for results. It never lies outside `outputs/research/`. Trials have their own place."""
    base = REPOSITORY / study()["folder"] if root == RESULTS else root
    folder = (base / "trial" if trial else base).joinpath(*parts).resolve()
    if not folder.is_relative_to(root.resolve()):
        raise ValueError(f"{folder} is outside {root}")
    return folder


def unused_seeds(entry: Mapping[str, int]) -> range:
    """The seeds of a set of scenes. Raises ValueError if one of them was used before this study."""
    seeds = range(entry["first_seed"], entry["first_seed"] + entry["count"])
    for first, last in study()["used_seeds"]:
        if seeds.start <= last and first < seeds.stop:
            raise ValueError(f"scenes {seeds.start} to {seeds.stop - 1} overlap the used ones {first} to {last}")
    return seeds


def run_name(error_m: float, use_speeds: bool, seed: int) -> str:
    return f"error_{round(error_m * 1000):02d}_{'speeds' if use_speeds else 'no_speeds'}_seed_{seed}"


def policy_config(error_m: float, use_speeds: bool, seed: int, joint_noise_rad: float | None = None) -> dict[str, Any]:
    """The full configuration of one training."""
    settings = study()
    config = settings["policy"]
    config["use_speeds"] = use_speeds
    config["training"]["seed"] = seed
    if joint_noise_rad is not None:
        config["training"]["joint_noise_rad"] = joint_noise_rad
    config["sight"] = {"error_m": error_m, **settings["sight"]}
    return config


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_provenance(folder: Path, files: Sequence[Path], **details: Any) -> None:
    """Store what made the results in a folder: commit, config and hashes of the files they are made from."""
    content = {
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "study": study(),
        "files": {path.relative_to(REPOSITORY).as_posix(): _sha256(path) for path in files},
        **details,
    }
    (folder / "provenance.json").write_text(json.dumps(content, indent=2), encoding="utf-8")
