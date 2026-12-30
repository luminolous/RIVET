"""The frozen English sentence encoder."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

VECTOR_SIZE = 384
VECTORS = ("sentence", "words", "both")


class SentenceEncoder:
    """Turns sentences into vectors. Runs on the CPU, reads local files only and is never trained."""

    def __init__(self, folder: Path) -> None:
        if not (folder / "model.safetensors").exists():
            raise FileNotFoundError(f"no encoder in {folder}; scripts/train_reader.py downloads it")
        self._model = SentenceTransformer(str(folder), device="cpu", local_files_only=True)

    def encode(self, texts: Sequence[str], vectors: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectors (sentences x words x 384) and which of them are real (sentences x words).

        `vectors` is `sentence` for one vector per sentence, `words` for one per word piece, or `both` for the
        sentence vector followed by the word vectors. Every word vector already depends on the whole sentence.
        """
        if vectors not in VECTORS:
            raise ValueError(f"unknown kind of vectors {vectors!r}; available: {VECTORS}")
        if vectors == "both":
            parts = [self.encode(texts, kind) for kind in ("sentence", "words")]
            return torch.cat([values for values, _ in parts], 1), torch.cat([real for _, real in parts], 1)
        if vectors == "sentence":
            found = self._model.encode(list(texts), convert_to_tensor=True, show_progress_bar=False)
            return found[:, None].float(), torch.ones(len(found), 1, dtype=torch.bool)
        words = self._model.encode(list(texts), output_value="token_embeddings", show_progress_bar=False)
        padded = torch.zeros(len(words), max(map(len, words)), VECTOR_SIZE)
        real = torch.zeros(padded.shape[:2], dtype=torch.bool)
        for row, values in enumerate(words):
            padded[row, : len(values)] = values
            real[row, : len(values)] = True
        return padded, real
