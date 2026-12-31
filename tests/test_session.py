"""What the robot is asked to do next in a scene that goes on."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rivet.sim import load_objects
from rivet.tasks import CannotDo, Command, Session, find_problems, load_layout

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TASKS, OBJECTS = (yaml.safe_load((CONFIGS / f"{n}.yaml").read_text(encoding="utf-8")) for n in ("tasks", "objects"))
LAYOUT = load_layout(TASKS)
KINDS = {"screw_1": "screw", "screw_2": "screw", "pliers": "pliers", "nut": "nut"}
FREE = {name: np.array([0.1 * i - 0.15, 0.35, 0.0]) for i, name in enumerate(KINDS)}


def at(place):
    return np.array([*LAYOUT.places[place].centre_m, 0.0])


def fetch(kind):
    return Command("fetch", kind, "hand_over_zone")


def test_the_user_takes_what_was_fetched_before():
    session = Session(LAYOUT, KINDS)
    assert session.prepare(fetch("screw"), FREE) == (KINDS, {})
    positions = {**FREE, "screw_1": at("hand_over_zone")}
    kinds, moves = session.prepare(fetch("screw"), positions)
    assert set(kinds) == {"screw_2", "pliers", "nut"} and set(moves) == {"screw_1"}
    x, y, _ = moves["screw_1"]
    assert not any(place.contains(np.array([x, y])) for place in LAYOUT.places.values())
    positions |= {"screw_1": np.array([x, y, 0.0]), "screw_2": at("hand_over_zone")}
    with pytest.raises(CannotDo, match="in the hand-over zone already"):
        session.prepare(fetch("screw"), positions)
    kinds, moves = session.prepare(fetch("nut"), positions)
    assert set(kinds) == {"pliers", "nut"} and moves["screw_2"][:2] != (x, y)
    with pytest.raises(CannotDo, match="you have the screw already"):
        session.prepare(fetch("screw"), positions)


def test_tidy_also_brings_home_what_was_fetched():
    kinds, moves = Session(LAYOUT, KINDS).prepare(Command("tidy"), {**FREE, "pliers": at("hand_over_zone")})
    assert kinds == KINDS and not moves


def test_what_is_put_away_is_left_alone():
    session = Session(LAYOUT, KINDS)
    positions = {**FREE, "screw_1": at("right_bin"), "pliers": at("tool_rack")}
    assert set(session.prepare(Command("tidy"), positions)[0]) == {"screw_2", "nut"}
    assert set(session.prepare(Command("sort", "screw", "left_bin"), positions)[0]) == {"screw_2", "nut"}
    with pytest.raises(CannotDo, match="put away in the tool rack"):
        session.prepare(fetch("pliers"), positions)
    with pytest.raises(CannotDo, match="there already"):
        session.prepare(Command("tidy", "pliers"), positions)
    with pytest.raises(CannotDo, match="no cable on the bench"):
        session.prepare(fetch("cable"), positions)
    with pytest.raises(CannotDo, match="everything is put away"):
        session.prepare(Command("tidy"), {name: at("left_bin") for name in KINDS})


def test_fetching_one_of_several_must_leave_the_others():
    def problems(command, after):
        poses = [{name: (spot, np.eye(3)) for name, spot in spots.items()} for spots in (FREE, after)]
        return find_problems(command, LAYOUT, load_objects(OBJECTS), KINDS, *poses, TASKS)

    one = {**FREE, "screw_2": at("hand_over_zone")}
    assert problems(fetch("screw"), one) == []
    assert problems(fetch("screw"), FREE)
    assert problems(fetch("screw"), {**one, "screw_1": FREE["screw_1"] + [0.0, 0.03, 0.0]})
    assert problems(Command("sort", "screw", "left_bin"), {**FREE, "screw_2": at("left_bin")})
