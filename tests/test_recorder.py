"""Demonstrations of the classical controller and their replay through the environment."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rivet.data import DATA_CONFIG_NAMES, Recorder
from rivet.envs import ACTION_SIZE, STATE_SIZES, BenchEnv

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = {
    name: yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    for name in DATA_CONFIG_NAMES
}
SORT_SEED = 1002  # a scene with several objects to sort


@pytest.fixture(scope="module")
def env():
    env = BenchEnv({**CONFIGS, "observation": {"cameras": {}}})
    yield env
    env.close()


@pytest.fixture(scope="module")
def recording(env):
    return Recorder(env, CONFIGS).record(SORT_SEED, "sort")


def test_every_move_becomes_one_demonstration(env, recording):
    command = recording.command
    named = [kind for kind in env.scene.kinds.values() if kind == command.kind]
    assert recording.problems == []
    assert len(recording.demonstrations) == len(named) > 1
    for demonstration in recording.demonstrations:
        assert (demonstration.kind, demonstration.place) == (command.kind, command.place)
        assert demonstration.placed
        length = len(demonstration.actions)
        assert 50 < length < 200  # a move takes about ten seconds
        assert demonstration.actions.shape == (length, ACTION_SIZE)
        assert {k: v.shape for k, v in demonstration.observations.items()} == {
            name: (length, size) for name, size in STATE_SIZES.items()
        }
        # The hand is empty at the start and at the end, and holds something in between.
        touch = demonstration.observations["finger_touch_n"].min(axis=1)
        assert touch[0] == touch[-1] == 0.0 and touch.max() > 0.5


def test_actions_are_valid_and_change_smoothly(env, recording):
    low, high = env.action_space.low, env.action_space.high
    actions = recording.actions
    assert ((actions >= low - 1e-6) & (actions <= high + 1e-6)).all()
    assert np.linalg.norm(np.diff(actions[:, :3], axis=0), axis=1).max() < 0.12  # metres per action


def test_replay_reaches_the_same_result(env, recording):
    observation, info = env.reset(seed=SORT_SEED, options={"task": "sort", "mode": "some"})
    first = recording.demonstrations[0].observations
    for name in STATE_SIZES:
        np.testing.assert_allclose(observation[name], first[name][0], atol=1e-6, err_msg=name)
    for action in recording.actions:
        *_, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    assert info["success"], info


def test_recording_is_repeatable(env, recording):
    again = Recorder(env, CONFIGS).record(SORT_SEED, "sort")
    np.testing.assert_array_equal(again.actions, recording.actions)


def test_images_are_recorded_when_the_environment_has_cameras():
    small = {"render_size": [32, 32], "image_size": [32, 32]}
    env = BenchEnv({**CONFIGS, "observation": {"cameras": {"wrist_cam": small}}})
    try:
        demonstration = Recorder(env, CONFIGS).record(1, "fetch").demonstrations[0]
    finally:
        env.close()
    images = demonstration.observations["wrist_cam"]
    assert images.shape == (len(demonstration.actions), 32, 32, 3) and images.dtype == np.uint8
    assert not np.array_equal(images[0], images[-1])
