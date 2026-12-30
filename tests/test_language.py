import re
from pathlib import Path

import pytest
import yaml

from rivet.language import PARTS, SentenceBook, normalized
from rivet.tasks import load_layout

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


CONFIG = load("language")
LAYOUT = load_layout(load("tasks"))
BOOK = SentenceBook(CONFIG, LAYOUT)
SENTENCES = {part: BOOK.sentences(part) for part in PARTS}


def names_in(kind):
    return [form for part in CONFIG["objects"][kind].values() for name in part for form in name]


def test_there_are_19_commands():
    commands = BOOK.commands()
    assert len(commands) == len(set(commands)) == 10 + 4 * 2 + 1


@pytest.mark.parametrize("part", PARTS)
def test_every_command_and_refusals_are_in_every_part(part):
    assert {s.command for s in SENTENCES[part]} == {*BOOK.commands(), None}


def test_no_sentence_and_no_wording_is_in_two_parts():
    for one, other in (("training", "validation"), ("training", "held_back"), ("validation", "held_back")):
        assert not {normalized(s.text) for s in SENTENCES[one]} & {normalized(s.text) for s in SENTENCES[other]}
        assert not {normalized(s.wording) for s in SENTENCES[one]} & {normalized(s.wording) for s in SENTENCES[other]}


def test_names_of_validation_and_test_are_not_in_training():
    training = [f" {normalized(s.text)} " for s in SENTENCES["training"]]
    for entry in (*CONFIG["objects"].values(), *CONFIG["bins"].values()):
        for part in ("validation", "held_back"):
            for name in entry[part]:
                for form in [name] if isinstance(name, str) else name:
                    if form != "pliers":  # the plural of plier is a usual name
                        assert not any(f" {normalized(form)} " in text for text in training), form


@pytest.mark.parametrize("part", PARTS)
def test_no_sentence_has_two_meanings(part):
    meanings = {}
    for sentence in (*BOOK._commands(part), *BOOK._refused(part)):
        assert meanings.setdefault(normalized(sentence.text), sentence.command) == sentence.command, sentence.text


def test_no_name_stands_for_two_objects():
    names = [normalized(name) for kind in LAYOUT.homes for name in set(names_in(kind))]
    assert len(names) == len(set(names))


def test_held_back_objects_are_never_named():
    texts = [s.text for part in PARTS for s in SENTENCES[part]] + [s.text for s in BOOK.function_sentences()]
    assert not [text for text in texts if re.search(r"\b(marker|pens?|bearings?|sensor)\b", text.lower())]


def test_sentences_are_complete_and_well_formed():
    for sentence in (s for part in PARTS for s in SENTENCES[part]):
        text = sentence.text
        assert text[0].isupper() and text[-1] in ".?" and not set("{}") & set(text) and "  " not in text, text
        wrong = r"\b[Aa] ([aeio]|Allen)|\ba (combination |gripping )?pliers\b|(?<!pair of )pliers is\b"
        assert not re.search(wrong, text), text


def test_left_and_right_match_the_command():
    for sentence in (s for part in PARTS for s in SENTENCES[part] if s.command and s.command.task == "sort"):
        side, other = ("left", "right") if sentence.command.place == "left_bin" else ("right", "left")
        assert side in sentence.text and other not in sentence.text, sentence.text


def test_new_combinations_can_be_left_out():
    pairs = BOOK.new_combinations()
    assert pairs
    kept = {s.command for s in BOOK.sentences("training", without=pairs) if s.command}
    assert {(c.kind, c.place) for c in set(BOOK.commands()) - kept} == set(pairs)
    for kind, place in pairs:
        assert any(c.task == "sort" and c.kind == kind for c in kept)
        assert any(c.task == "sort" and c.place == place for c in kept)


def test_function_sentences_name_no_object():
    sentences = BOOK.function_sentences()
    assert {s.command.kind for s in sentences} == set(LAYOUT.homes)
    names = {normalized(name) for kind in LAYOUT.homes for name in names_in(kind)}
    for sentence in sentences:
        assert not [name for name in names if f" {name} " in f" {normalized(sentence.text)} "], sentence.text


@pytest.mark.parametrize("part", PARTS)
def test_contrast_pairs_differ_only_in_one_name(part):
    pairs = BOOK.contrast_pairs(part)
    assert any(a.command.task == "sort" for a, _ in pairs) and any(a.command.task == "fetch" for a, _ in pairs)
    for one, other in pairs:
        assert one.command != other.command and one.command.task == other.command.task
        assert one.wording == other.wording and one.text != other.text


def test_config_must_match_the_bench():
    with pytest.raises(ValueError):
        SentenceBook({**CONFIG, "objects": {"hammer": {}}}, LAYOUT)
