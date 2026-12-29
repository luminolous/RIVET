"""One recorded move of one object, and the HDF5 file that holds many of them.

File layout: `episodes/<number>/` with `actions`, `state/<name>`, `images/<camera>/` (all JPEG files
in a row, and where each one starts) and `exact/objects`. The last one holds exact object poses, which
an image policy must never see. `commands` lists every recorded command, also the discarded ones.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image

FORMAT = 1


@dataclass(frozen=True)
class Episode:
    """One move, as it is stored. Images are JPEG files."""

    info: dict[str, Any]
    """Seed, position in the command, the command itself, and the moved object."""
    actions: np.ndarray
    state: dict[str, np.ndarray]
    images: dict[str, list[bytes]]
    object_poses: np.ndarray
    """Exact position and quaternion of every object, as steps x objects x 7."""


def encode_image(image: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality, subsampling=0)
    return buffer.getvalue()


def decode_image(data: bytes | np.ndarray) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(bytes(data))))


class EpisodeWriter:
    """Adds commands and their episodes to a file. An existing file is continued."""

    def __init__(self, path: Path, settings: Mapping[str, Any]) -> None:
        """`settings` is everything that shapes the data. A file with other settings is refused."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(path, "a")
        text = json.dumps({"format": FORMAT, **settings}, sort_keys=True)
        if "settings" not in self._file.attrs:
            self._file.attrs["settings"] = text
            self._file.create_group("episodes")
            self._file.create_group("commands")
        elif self._file.attrs["settings"] != text:
            self._file.close()
            raise ValueError(f"{path} was recorded with other settings; use another folder")

    def __enter__(self) -> EpisodeWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self._file.close()

    @property
    def seeds(self) -> set[int]:
        """Seeds of all commands in the file, also the discarded ones."""
        return {int(seed) for seed in self._file["commands"]}

    def add(self, seed: int, summary: Mapping[str, Any], episodes: list[Episode]) -> None:
        """Store one command. The command is listed last, so an interrupted one is recorded again."""
        for episode in episodes:
            name = f"{seed}_{episode.info['move']:02d}"
            if name in self._file["episodes"]:
                del self._file["episodes"][name]
            group = self._file["episodes"].create_group(name)
            for key, value in episode.info.items():
                group.attrs[key] = value
            group["actions"] = episode.actions
            for key, values in episode.state.items():
                group[f"state/{key}"] = values
            for camera, files in episode.images.items():
                group[f"images/{camera}/data"] = np.frombuffer(b"".join(files), dtype=np.uint8)
                group[f"images/{camera}/starts"] = np.cumsum([0, *map(len, files)])
            group["exact/objects"] = episode.object_poses
        self._file["commands"].attrs[str(seed)] = json.dumps(summary)
        self._file["commands"].create_group(str(seed))
        self._file.flush()


def read_commands(path: Path) -> dict[int, dict[str, Any]]:
    """The summary of every command in a file, by seed."""
    with h5py.File(path, "r") as file:
        return {int(seed): json.loads(text) for seed, text in file["commands"].attrs.items()}
