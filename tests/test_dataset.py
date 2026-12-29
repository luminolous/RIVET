"""Storing demonstrations, reading them back, and keeping the splits apart."""

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import yaml

from rivet.data import (
    DATA_CONFIG_NAMES,
    Collector,
    DemonstrationDataset,
    Episode,
    EpisodeWriter,
    decode_image,
    encode_image,
    read_commands,
    split_of,
    split_seeds,
)
from rivet.envs import STATE_SIZES, BenchEnv

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = {
    name: yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    for name in (*DATA_CONFIG_NAMES, "dataset")
}
SETTINGS = {"rate": 10}


def small_episode(length, seed=7, move=0):
    """Made-up data in which every value tells its step."""
    steps = np.arange(length, dtype=np.float32)
    images = [np.full((8, 12, 3), 10 * step, np.uint8) for step in range(length)]
    return Episode(
        info={"seed": seed, "move": move, "kind": "nut", "objects": ["nut", "pcb"]},
        actions=np.repeat(steps[:, None], 15, axis=1),
        state={"finger_touch_n": np.repeat(steps[:, None], 3, axis=1)},
        images={"wrist_cam": [encode_image(image, 95) for image in images]},
        object_poses=np.zeros((length, 2, 7), np.float32) + steps[:, None, None],
    )


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "train.h5"
    with EpisodeWriter(path, SETTINGS) as writer:
        writer.add(7, {"problem": "", "moves": 2}, [small_episode(5), small_episode(3, move=1)])
        writer.add(8, {"problem": "replay: timeout", "moves": 0}, [])
    return path


def test_samples_hold_one_moment_and_the_following_actions(path):
    dataset = DemonstrationDataset(path, action_count=4)
    assert len(dataset) == 8 and dataset.names == ["7_00", "7_01"]
    sample = dataset[3]
    assert sample["wrist_cam"].shape == (8, 12, 3) and abs(int(sample["wrist_cam"][0, 0, 0]) - 30) <= 2
    np.testing.assert_array_equal(sample["finger_touch_n"], [3, 3, 3])
    np.testing.assert_array_equal(sample["actions"][:, 0], [3, 4, 4, 4])
    np.testing.assert_array_equal(sample["is_real"], [True, True, False, False])
    first_of_next = dataset[5]
    assert first_of_next["episode"] == 1 and dataset.infos[1]["move"] == 1
    np.testing.assert_array_equal(first_of_next["actions"][:, 0], [0, 1, 2, 2])
    with pytest.raises(IndexError):
        dataset[8]


def test_exact_poses_only_come_on_request(path):
    assert not any("pose" in key or "object" in key for key in DemonstrationDataset(path, 4)[0])
    assert DemonstrationDataset(path, 4, exact_poses=True)[6]["object_poses"].shape == (2, 7)


def test_dataset_can_move_to_a_loader_process(path):
    dataset = DemonstrationDataset(path, 2)
    dataset[0]  # opens the file
    copy = pickle.loads(pickle.dumps(dataset))
    np.testing.assert_array_equal(copy[4]["wrist_cam"], dataset[4]["wrist_cam"])


def test_a_file_can_be_continued_but_only_with_the_same_settings(path):
    with EpisodeWriter(path, SETTINGS) as writer:
        assert writer.seeds == {7, 8}
        writer.add(9, {"problem": "", "moves": 1}, [small_episode(4, seed=9)])
    assert len(DemonstrationDataset(path, 1)) == 12
    assert read_commands(path)[8]["problem"] == "replay: timeout"
    with pytest.raises(ValueError, match="other settings"):
        EpisodeWriter(path, {"rate": 20})


def test_images_keep_their_colours():
    image = np.zeros((16, 16, 3), np.uint8)
    image[:, ::4] = [250, 40, 30]  # thin red lines, like small parts from far away
    assert np.abs(decode_image(encode_image(image, 95)).astype(int) - image).mean() < 6


def test_splits_do_not_overlap():
    config = CONFIGS["dataset"]
    ranges = {split: split_seeds(config, split, config["splits"][split]["max_commands"]) for split in config["splits"]}
    assert set(ranges) == {"train", "validation", "test"}
    for split, seeds in ranges.items():
        assert split_of(config, seeds[0]) == split_of(config, seeds[-1]) == split
        for other, others in ranges.items():
            assert other == split or seeds[-1] < others[0] or others[-1] < seeds[0]
    assert split_of(config, 900) is None  # seeds of the earlier tests
    with pytest.raises(ValueError, match="room"):
        split_seeds(config, "train", config["splits"]["train"]["max_commands"] + 1)


def test_collected_episodes_match_what_the_environment_shows(tmp_path):
    """Store a sort command, read it back and replay the stored actions once more."""
    small = {"render_size": [48, 48], "image_size": [48, 32]}
    configs = {**CONFIGS, "observation": {"cameras": {"overhead_cam": small}}}
    seed = CONFIGS["dataset"]["splits"]["validation"]["first_seed"] + 1  # the second entry of the cycle
    collector = Collector(configs)
    try:
        summary, episodes = collector.collect(seed)
    finally:
        collector.close()
    assert summary["problem"] == "" and summary["moves"] == len(episodes) >= 1
    json.dumps(summary)
    with EpisodeWriter(tmp_path / "x.h5", SETTINGS) as writer:
        writer.add(seed, summary, episodes)
    dataset = DemonstrationDataset(tmp_path / "x.h5", 1, exact_poses=True)
    assert len(dataset) == summary["steps"]

    env = BenchEnv(configs)
    try:
        observation, info = env.reset(seed=seed, options={"task": summary["task"], "mode": summary["mode"]})
        for index in range(len(dataset)):
            sample = dataset[index]
            for name in STATE_SIZES:
                np.testing.assert_array_equal(sample[name], observation[name], err_msg=name)
            assert np.abs(sample["overhead_cam"].astype(int) - observation["overhead_cam"]).mean() < 6
            details = dataset.infos[sample["episode"]]
            row = list(details["objects"]).index(details["object"])
            position = env.robot.object_pose(details["object"])[0]
            np.testing.assert_allclose(sample["object_poses"][row, :3], position, atol=1e-6)
            observation, _, terminated, _, info = env.step(sample["actions"][0])
        assert terminated and info["success"]
    finally:
        env.close()
