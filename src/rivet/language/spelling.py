"""Corrects typing mistakes in the words that the reader knows, before a sentence is read."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from pathlib import Path


class Spelling:
    """Replaces a word that is no English word by a known word that differs in one or two letters.

    A word that is spelled correctly is never changed, also if the reader does not know it: a real word that looks
    like the name of an object must not become that object. The first letter must be right, unless it only changed
    places with the second.
    """

    def __init__(
        self, known: Collection[str], names: Collection[str], english: Collection[str], short_forms: Mapping[str, str]
    ) -> None:
        """`known` are the words of the training sentences, `names` those of them in names of objects and bins.

        `english` are other words that are spelled correctly.
        """
        self._names = set(names)
        self._known = sorted({word for word in known if len(word) >= 3 and word.isalpha()})
        self._correct = {*known, *english}
        self._short_forms = short_forms

    def corrected(self, text: str) -> str:
        """The sentence with short forms written out and typing mistakes corrected."""
        return re.sub(r"\b[A-Za-z']+\b", lambda match: self._word(match[0]), text)

    def _word(self, word: str) -> str:
        small = word.lower()
        if small in self._short_forms:
            return self._short_forms[small]
        if len(small) < 3 or "'" in small or small in self._correct:
            return word
        most = 1 if len(small) < 8 else 2
        found = []
        for known in self._known:
            if abs(len(known) - len(small)) <= most and _same_start(small, known):
                apart = distance(small, known)
                if apart <= most:
                    # Letters in another order are the likeliest mistake. After that, names go before other words.
                    swapped, name = sorted(known) == sorted(small), known in self._names
                    found.append((apart, not swapped, not name, set(known) != set(small), known))
        return min(found)[-1] if found else word


def distance(one: str, other: str) -> int:
    """Letters to add, leave out, replace or swap with their neighbour to turn one word into the other."""
    before, last = [], list(range(len(other) + 1))
    for i, a in enumerate(one, 1):
        row = [i]
        for j, b in enumerate(other, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (a != b)))
            if i > 1 and j > 1 and a == other[j - 2] and one[i - 2] == b:
                row[j] = min(row[j], before[j - 2] + 1)
        before, last = last, row
    return last[-1]


def english_words(encoder_folder: Path) -> set[str]:
    """The whole words in the word list of the encoder: about 20,000 common English words."""
    lines = (encoder_folder / "vocab.txt").read_text(encoding="utf-8").splitlines()
    return {line for line in lines if line.isalpha() and line.isascii()}


def _same_start(one: str, other: str) -> bool:
    return one[0] == other[0] or one[:2] == other[1::-1]
