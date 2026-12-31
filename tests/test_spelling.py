from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")

from rivet.language import SentenceBook, normalized
from rivet.language.spelling import Spelling, distance, english_words
from rivet.tasks import load_layout

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


BOOK = SentenceBook(load("language"), load_layout(load("tasks")))
SHORT_FORMS = load("reader")["short_forms"]
ENGLISH = {"cattle", "wine", "bout", "vault", "cases"}
SPELLING = Spelling(BOOK.words(), BOOK.name_words(), ENGLISH, SHORT_FORMS)


@pytest.mark.parametrize(
    "one, other, apart", [("nut", "nut", 0), ("nut", "nuts", 1), ("lfet", "left", 1), ("vail", "vial", 1), ("", "ab", 2)]
)
def test_distance(one, other, apart):
    assert distance(one, other) == distance(other, one) == apart


@pytest.mark.parametrize(
    "typed, meant",
    [
        ("Hand me the screwdrivr.", "Hand me the screwdriver."),
        ("Put the scerws in the rihgt bin", "Put the screws in the right bin"),
        ("the calbe plz", "the cable please"),
        ("Gimme the pleirs, pls!", "Gimme the pliers, please!"),
        ("Dont touch the vail.", "don't touch the vial."),
        ("Bring me the encloseure", "Bring me the enclosure"),
        ("Tidy up the wrokbench", "Tidy up the workbench"),
        ("Drop the blts in the lett bin", "Drop the bolts in the left bin"),  # not belts, not let
        ("I need the hamer", "I need the hammer"),  # a wrong object must not become one of the bench
    ],
)
def test_mistakes_are_corrected(typed, meant):
    assert SPELLING.corrected(typed) == meant


def test_real_and_unknown_words_stay():
    for text in ("Bring me the wine and the cattle.", "The vault, 'bout noon.", "Put an M12 x in the xylophone.", ""):
        assert SPELLING.corrected(text) == text


def test_training_sentences_are_never_changed():
    texts = [s.text for s in BOOK.sentences("training")]
    assert not [text for text in texts if normalized(SPELLING.corrected(text)) != normalized(text)]


def test_english_words_are_whole_words(tmp_path):
    (tmp_path / "vocab.txt").write_text("[PAD]\n##ing\nbin\n12\nwine\n", encoding="utf-8")
    assert english_words(tmp_path) == {"bin", "wine"}
