"""Splitting a command into moves with what the images show."""

from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from rivet.policy.images import SPOTS, Cameras, Findings
from rivet.policy.moves import MovePlanner
from rivet.policy.tracker import ObjectTracker

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
ARM = np.array([0.0, 0.6, 0.0, 1.5, 0.0, 1.04, 0.0])


def load(name):
    return yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


OBSERVATION, CONFIG, TASKS = load("observation"), load("finder"), load("tasks")
KINDS = list(CONFIG["symmetry"])
VIEWS = {camera: Cameras(OBSERVATION).view(camera, ARM) for camera in ("wrist_cam", "overhead_cam")}
EMPTY = {"arm_positions_rad": ARM, "finger_touch_n": np.zeros(3)}


def bench(objects, blind=()):
    """What the cameras find if objects lie at these places. Cameras in `blind` see nothing."""
    result = {}
    for camera, view in VIEWS.items():
        pixels, share = torch.zeros(1, len(KINDS), SPOTS, 2), torch.zeros(1, len(KINDS), SPOTS)
        for kind, spots in objects.items():
            found = [view.project(np.array([[*spot, 0.0]])) for spot in spots]
            visible = [pixel[0] for pixel, inside in found if inside[0] and camera not in blind]
            for number, pixel in enumerate(visible):
                pixels[0, KINDS.index(kind), number] = torch.tensor(pixel)
                share[0, KINDS.index(kind), number] = 0.96 / len(visible)
        direction = torch.zeros(1, len(KINDS), SPOTS, 2)
        direction[..., 0] = 1.0
        result[camera] = Findings(pixels, direction, share)
    return result


@pytest.fixture
def parts():
    return MovePlanner(CONFIG, TASKS), ObjectTracker(CONFIG, OBSERVATION)


def test_the_nearest_object_that_is_not_in_its_place_goes_first(parts):
    planner, tracker = parts
    hand = tracker.hand_position_m(EMPTY)[:2]
    planner.start("tidy", None, None)
    bin_slot = planner.goal("screw").slot[:2]
    seen = bench({"screw": [bin_slot, hand + [0.1, 0.0], hand - [0.2, 0.0]], "pcb": [hand + [0.0, 0.15]]})
    goal = planner.choose(tracker, EMPTY, seen)
    assert (goal.kind, goal.place) == ("screw", "left_bin")
    np.testing.assert_allclose(planner.chosen_spot, hand + [0.1, 0.0], atol=1e-3)
    np.testing.assert_allclose(tracker.update(EMPTY, seen).position_m[:2], hand + [0.1, 0.0], atol=1e-3)
    # Sorting only looks at the named kind, and puts it where the command says.
    planner.start("sort", "pcb", "left_bin")
    goal = planner.choose(tracker, EMPTY, seen)
    assert (goal.kind, goal.place) == ("pcb", "left_bin")
    planner.start("sort", "nut", "left_bin")
    assert planner.choose(tracker, EMPTY, seen) is None


def test_the_tracker_keeps_to_the_chosen_copy(parts):
    planner, tracker = parts
    hand = tracker.hand_position_m(EMPTY)[:2]
    near, far = hand + [0.05, 0.0], hand - [0.1, 0.0]
    planner.start("sort", "nut", "left_bin")
    planner.choose(tracker, EMPTY, bench({"nut": [far, near]}))
    for _ in range(3):
        found = tracker.update(EMPTY, bench({"nut": [far, near]}))
    np.testing.assert_allclose(found.position_m[:2], near, atol=1e-3)
    # Now only the other one is visible. It is not taken for the chosen one.
    for _ in range(CONFIG["moves"]["max_unseen_steps"]):
        assert not planner.is_over(tracker, EMPTY)
        found = tracker.update(EMPTY, bench({"nut": [far]}))
    np.testing.assert_allclose(found.position_m[:2], near, atol=1e-3)
    assert planner.is_over(tracker, EMPTY)


def test_weak_answers_next_to_an_object_are_not_copies(parts):
    _, tracker = parts
    seen = bench({"nut": [(0.1, 0.4), (0.11, 0.41), (-0.1, 0.4)]})
    seen["overhead_cam"].confidence[0, KINDS.index("nut"), :3] = torch.tensor([0.85, 0.06, 0.04])
    found = tracker.candidates(EMPTY, seen, ["nut", "screw"])
    assert [kind for kind, _, _ in found] == ["nut"]


def test_filled_slots_are_not_used_again(parts):
    planner, _ = parts
    planner.start("tidy", None, None)
    slots = []
    for kind in ("screw", "nut", "screw", "nut", "screw", "nut"):
        goal = planner.goal(kind)
        planner.fill(goal)
        slots.append(tuple(goal.slot[:2]))
    assert len(set(slots)) == 6
    planner.start("tidy", None, None)
    assert tuple(planner.goal("screw").slot[:2]) == slots[0]


def test_a_move_is_over_when_the_hand_rose_after_it_let_go(parts):
    planner, tracker = parts
    hand = tracker.hand_position_m(EMPTY)[:2]
    planner.start("tidy", None, None)
    seen = bench({"pcb": [hand]})
    goal = planner.choose(tracker, EMPTY, seen)
    tracker.update(EMPTY, seen)
    held = {**EMPTY, "finger_touch_n": np.full(3, 4.0)}
    for _ in range(CONFIG["moves"]["min_held_steps"]):
        tracker.update(held, seen)
        assert not planner.is_over(tracker, held)
    tracker.update(EMPTY, seen)
    assert not planner.is_over(tracker, EMPTY)
    raised = {**EMPTY, "arm_positions_rad": ARM - [0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0]}
    assert tracker.hand_position_m(raised)[2] > tracker.hand_position_m(EMPTY)[2] + CONFIG["moves"]["rise_m"]
    tracker.update(raised, seen)
    assert planner.is_over(tracker, raised)
    # It was let go outside its place, so the slot is still free.
    planner.close(goal)
    np.testing.assert_array_equal(planner.goal("pcb").slot, goal.slot)
    assert planner.choose(tracker, EMPTY, seen).kind == "pcb"


def test_copies_in_the_config_match_the_scenes():
    copies = {kind for kind, count in TASKS["scenes"]["max_copies"].items() if count > 1}
    assert set(CONFIG["tracker"]["copies"]) == copies
    assert max(TASKS["scenes"]["max_copies"].values()) <= SPOTS


def test_the_wrist_camera_decides_what_is_under_the_hand(parts):
    _, tracker = parts
    hand = tracker.hand_position_m(EMPTY)[:2]
    ghost = bench({"nut": [hand], "pcb": [(-0.2, 0.5)]}, blind=("wrist_cam",))
    assert [kind for kind, _, _ in tracker.candidates(EMPTY, ghost, ["nut", "pcb"])] == ["pcb"]


def test_an_object_that_cannot_be_grasped_waits(parts):
    planner, tracker = parts
    hand = tracker.hand_position_m(EMPTY)[:2]
    seen = bench({"pcb": [hand], "cable": [hand + [0.1, 0.0]]})
    planner.start("tidy", None, None)
    assert planner.choose(tracker, EMPTY, seen).kind == "pcb"
    for step in range(CONFIG["moves"]["max_search_steps"]):
        tracker.update(EMPTY, seen)
        assert planner.is_over(tracker, EMPTY) == (step == CONFIG["moves"]["max_search_steps"] - 1)
    goal = planner.choose(tracker, EMPTY, seen)
    assert goal.kind == "cable"
    planner.fill(goal)
    assert planner.choose(tracker, EMPTY, seen).kind == "pcb"


def test_touching_something_far_from_the_object_is_not_holding_it(parts):
    _, tracker = parts
    hand = tracker.hand_position_m(EMPTY)[:2]
    for away, held in ((0.02, True), (0.15, False)):
        tracker.start("pcb")
        tracker.update(EMPTY, bench({"pcb": [hand + [away, 0.0]]}))
        tracker.update({**EMPTY, "finger_touch_n": np.full(3, 4.0)}, bench({"pcb": [hand + [away, 0.0]]}))
        assert tracker.is_holding == held


def test_of_several_copies_the_nearest_is_fetched_and_no_other(parts):
    planner, tracker = parts
    hand = tracker.hand_position_m(EMPTY)[:2]
    seen = bench({"nut": [hand - [0.12, 0.0], hand + [0.06, 0.0]]})
    planner.start("fetch", "nut", "hand_over_zone")
    goal = planner.choose(tracker, EMPTY, seen)
    np.testing.assert_allclose(planner.chosen_spot, hand + [0.06, 0.0], atol=1e-3)
    planner.fill(goal)
    assert planner.choose(tracker, EMPTY, seen) is None
    # The user takes it, so the next command can fetch the other one.
    planner.start("fetch", "nut", "hand_over_zone", resume=True)
    assert planner.choose(tracker, EMPTY, seen) is not None


def test_slots_stay_filled_if_the_scene_goes_on(parts):
    planner, _ = parts
    planner.start("sort", "screw", "left_bin")
    first = planner.goal("screw")
    planner.finish(first)  # nothing was held, so nothing was put there
    np.testing.assert_array_equal(planner.goal("screw").slot, first.slot)
    planner.fill(first)
    planner.start("tidy", None, None, resume=True)
    assert np.linalg.norm(planner.goal("nut").slot[:2] - first.slot[:2]) > 0.05
    planner.start("tidy", None, None)
    np.testing.assert_array_equal(planner.goal("nut").slot, first.slot)
