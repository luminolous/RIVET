"""Settings and helpers of the test with new objects. No held-back object is grasped here."""

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")

from rivet.data import DATA_CONFIG_NAMES, Recorder
from rivet.envs import BenchEnv
from rivet.policy.evaluation import admit_new_objects, draw_alone, error_before_touch, evaluation_seeds

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


SETTINGS = load("new_objects")
CONFIGS = {name: load(name) for name in DATA_CONFIG_NAMES} | {"observation": {"cameras": {}}}
ADMITTED = admit_new_objects(CONFIGS, SETTINGS["may_roll"])


@pytest.fixture(scope="module")
def env():
    env = BenchEnv(ADMITTED)
    yield env
    env.close()


def test_pairs_go_from_every_held_back_object_to_a_known_one():
    entries = load("objects")["objects"]
    held_back = {kind for kind, entry in entries.items() if entry["set"] == "held_back"}
    assert set(SETTINGS["pairs"]) == held_back
    assert set(SETTINGS["pairs"].values()) <= set(load("finder")["symmetry"])
    rehearsed = {*SETTINGS["rehearsal_pairs"], *SETTINGS["rehearsal_pairs"].values()}
    assert not rehearsed & held_back


def test_scenes_are_free():
    seeds = set(range(SETTINGS["first_seed"], SETTINGS["first_seed"] + SETTINGS["scenes"]))
    used = {*evaluation_seeds(load("dataset"), load("policy_images"), "test", load("final_test")["scenes"])}
    language = load("instruction_test")
    used |= set(range(3060000, language["first_seed"] + language["scenes"]))
    assert not seeds & used and min(seeds) >= load("dataset")["splits"]["test"]["first_seed"]
    assert SETTINGS["rehearsal_first_seed"] < load("dataset")["splits"]["test"]["first_seed"]


def test_only_the_admitted_configs_know_new_objects(env):
    assert set(SETTINGS["pairs"]) <= set(env.items)
    assert not set(SETTINGS["pairs"]) & set(BenchEnv(CONFIGS).items)
    assert "marker_pen" not in CONFIGS["tasks"]["rest"]["may_roll"]


@pytest.mark.parametrize("kind", SETTINGS["pairs"])
def test_a_new_object_lies_alone_and_at_rest(env, kind):
    scene = draw_alone(ADMITTED, env, kind, 7)
    again = draw_alone(ADMITTED, env, kind, 7)
    assert scene.kinds == {kind: kind} and scene.command.kind == kind
    np.testing.assert_array_equal(scene.starts[kind][0], again.starts[kind][0])
    _, info = env.reset(options={"scene": scene})
    assert list(env.robot.objects) == [kind] and not info["failure"] and not info["collisions"]


def test_the_controller_records_a_given_scene(env):
    scene = draw_alone(ADMITTED, env, "nut", 3)
    recording = Recorder(env, ADMITTED).record(3, "fetch", scene=scene)
    assert recording.problems == [] and env.scene is scene


def test_error_before_touch():
    positions = np.zeros((4, 3))
    positions[2:, 0] = [0.004, 0.1]
    estimates = np.array([[0.5, 0, 0], [0.4, 0, 0], [0.024, 0, 0.3], [0.1, 0, 0]])
    assert error_before_touch(estimates, positions, 0.005) == pytest.approx(0.02)  # height does not count
    assert error_before_touch(estimates, positions, 1.0) == pytest.approx(0.0)
    assert error_before_touch(estimates[:2] + 1, np.array([[0, 0, 0], [1.0, 0, 0]]), 0.005) > 1
