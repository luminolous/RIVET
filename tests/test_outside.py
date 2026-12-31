import hashlib
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")

from rivet.language.outside import count_groups, find_cause, read_table, spread
from rivet.policy.evaluation import evaluation_seeds
from rivet.tasks import Command, load_layout

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


LAYOUT = load_layout(load("tasks"))
HEADER = "id,sentence,task,object,place\n"


def read(*rows):
    return read_table(HEADER + "\n".join(rows), load("language"), LAYOUT)


def test_labels_become_commands():
    table = read(
        '1,"Hand me the nut, please.",fetch,nut,hand_over_zone',
        "2,A,Fetch,Allen key,",
        "3,B,sort,circuit board,left",
        "4,C,sort,screw,right_bin",
        "5,D,tidy,,",
        "6,E,tidy,everything,",
        "7,F,refuse,,",
    )
    assert [s.command for s in table] == [
        Command("fetch", "nut", "hand_over_zone"),
        Command("fetch", "hex_key", "hand_over_zone"),
        Command("sort", "pcb", "left_bin"),
        Command("sort", "screw", "right_bin"),
        Command("tidy"),
        Command("tidy"),
        None,
    ]
    assert table[0].text == "Hand me the nut, please."
    assert count_groups(table) == {"fetch": 2, "sort": 2, "tidy": 2, "refuse": 1}


@pytest.mark.parametrize(
    "row", ["1,A,fetch,hammer,", "1,A,fetch,,", "1,A,sort,nut,", "1,A,sort,drinking_glass,left_bin", "1,A,move,nut,"]
)
def test_unknown_labels_are_not_guessed(row):
    with pytest.raises(ValueError, match="unknown labels"):
        read(row)


def test_backslashes_at_the_end_of_lines_are_ignored():
    rows = ['1,"Hand me the nut, please.",fetch,nut,', "2,B,sort,screw,left_bin", '3,"C",refuse,']
    copied = "\\\r\n".join([HEADER.strip(), *rows])
    assert "place\\" in copied
    assert read_table(copied, load("language"), LAYOUT) == read(*rows)


def test_other_columns_are_refused():
    with pytest.raises(ValueError, match="columns"):
        read_table("sentence,task\nA,tidy", load("language"), LAYOUT)


def test_sentences_take_turns():
    table = read("1,A,sort,nut,left", "2,B,tidy,,", "3,C,sort,pcb,right")
    assert [s.number for s in spread(table, "sort", 5)] == ["1", "3", "1", "3", "1"]
    with pytest.raises(ValueError):
        spread(table, "fetch", 5)


def test_a_sentence_that_was_not_understood_is_the_cause():
    right, wrong = Command("sort", "nut", "left_bin"), Command("sort", "nut", "right_bin")
    assert find_cause(right, None, "") == "sentence refused"
    assert find_cause(right, wrong, "not placed") == "sentence misread"
    assert find_cause(right, right, "collision") == "collision"


def test_the_sentences_of_earlier_tests_are_not_used_again():
    settings = load("instruction_test")
    assert settings["folder"] not in ("test", "second_test", "rehearsal")
    for name in ("instruction_test_sentences", "instruction_test_sentences_second"):
        assert settings["outside"]["file"] != f"configs/{name}.csv"
        used = hashlib.sha256((CONFIGS / f"{name}.csv").read_bytes()).hexdigest()
        assert settings["outside"]["sha256"] != used


def test_the_test_uses_free_scenes_and_the_agreed_limits():
    settings, first_test = load("instruction_test"), load("final_test")
    seeds = range(settings["first_seed"], settings["first_seed"] + settings["scenes"])
    assert seeds == range(3080000, 3080100)  # 3060000 to 3060099 and 3070000 to 3070099 were earlier tests
    used = evaluation_seeds(load("dataset"), load("policy_images"), "test", first_test["scenes"])
    assert not set(seeds) & set(used)
    assert settings["rehearsal_first_seed"] < load("dataset")["splits"]["test"]["first_seed"]
    assert settings["outside"]["counts"] == {"fetch": 50, "sort": 40, "tidy": 10, "refuse": 40}
    assert settings["min_confidence"] == load("reader")["min_confidence"]
    assert settings["limits"] == {
        "held_back": 0.95,
        "contrast_pairs": 0.95,
        "outside_commands": 95,
        "outside_refused": 36,
        "solved": {"fetch": 0.90, "sort": 0.80, "tidy": 0.70},
        "tidy_loss": 0.05,
        "wrong_command": {"fetch": 0.05, "sort": 0.05},
        "reading_time_s": 1.0,
    }
