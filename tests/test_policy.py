"""Samples, model, training and execution of the learned policy, on small made-up data."""

import copy
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml

from rivet.control import HandKinematics
from rivet.data import Episode, EpisodeWriter
from rivet.data.episodes import encode_image
from rivet.envs import ACTION_SIZE, CONFIG_NAMES, STATE_SIZES, BenchEnv, encode_action
from rivet.policy.evaluation import evaluation_seeds, find_cause, run_scene
from rivet.policy.execution import Policy, load_model
from rivet.policy.geometry import quaternion_to_matrix, rotation_from_vector, to_hand_frame, to_world_frame
from rivet.policy.images import ImageEncoder, vary_images
from rivet.policy.model import ActionTransformer, disturb
from rivet.policy.samples import CommandEncoder, PolicySamples
from rivet.policy.training import Trainer
from rivet.sim import Robot
from rivet.tasks import load_layout

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


ENCODER = CommandEncoder(load_layout(load("tasks")))
KINEMATICS = HandKinematics()
CONFIG = load("policy_fetch_exact")
CONFIG["model"].update(width=32, heads=2, encoder_layers=1, decoder_layers=1, dropout=0.0)
CONFIG["training"].update(
    steps=20, batch_size=16, warmup_steps=2, log_every=5, validate_every=10, save_every=10, learning_rate=3e-3
)
IMAGE_CONFIG = load("policy_fetch")
IMAGE_CONFIG["model"].update(width=32, heads=2, encoder_layers=1, decoder_layers=1)
IMAGE_CONFIG["training"].update(CONFIG["training"] | {"steps": 4, "joint_noise_rad": 0.0, "save_every": 4})
IMAGE_CONFIG["training"].update(log_every=2, validate_every=4, batch_size=8)
READY = np.array([0.0, 0.6, 0.0, 1.5, 0.0, 1.04, 0.0])


def made_up_episode(seed, task="fetch", length=24, images={}):
    """The hand moves straight to an object. Only the shapes and the relation to it are realistic."""
    rng = np.random.default_rng(seed)
    arms = READY + np.linspace(0, 1, length)[:, None] * rng.uniform(-0.2, 0.2, 7)
    end, rotation = KINEMATICS.pose(arms[-1])
    state = {name: np.zeros((length, size), np.float32) for name, size in STATE_SIZES.items()}
    state["arm_positions_rad"] = arms.astype(np.float32)
    poses = np.zeros((length, 2, 7), np.float32)
    poses[:, 1] = [*end, 1, 0, 0, 0]
    return Episode(
        info={
            "seed": seed, "move": 0, "task": task, "command_kind": "nut", "command_place": "hand_over_zone",
            "object": "nut", "kind": "nut", "place": "hand_over_zone", "objects": ["pcb", "nut"],
        },  # fmt: skip
        actions=np.stack([encode_action(*KINEMATICS.pose(arm), np.zeros(6)) for arm in [*arms[1:], arms[-1]]]),
        state=state,
        images=images,
        object_poses=poses,
    )


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "train.h5"
    with EpisodeWriter(path, {}) as writer:
        for seed in range(8):
            writer.add(seed, {"problem": ""}, [made_up_episode(seed)])
        writer.add(99, {"problem": ""}, [made_up_episode(99, task="sort")])
    return PolicySamples(path, CONFIG, ENCODER)


@pytest.fixture
def batch(samples):
    return torch.utils.data.default_collate([samples[i] for i in range(0, len(samples), 5)])


def test_samples_keep_only_the_wanted_tasks_and_the_right_object(samples):
    assert len(samples) == 8 * 24 and {info["task"] for info in samples.infos} == {"fetch"}
    sample = samples[23]
    np.testing.assert_allclose(sample["object_pose"][:3], sample["hand_position"], atol=1e-5)
    assert sample["is_real"].tolist() == [True] + [False] * 15
    assert sample["command"].sum() == 3


def test_hand_kinematics_matches_the_simulation_and_its_jacobian():
    robot = Robot("scenes/bench_empty.xml")
    arm = robot.arm_positions_rad
    for ours, theirs in zip(KINEMATICS.pose(arm), robot.site_pose("grasp_tcp")):
        np.testing.assert_allclose(ours, theirs, atol=1e-9)
    change = np.random.default_rng(0).normal(0, 1e-5, 7)
    moved = KINEMATICS.pose(arm + change)[0] - KINEMATICS.pose(arm)[0]
    np.testing.assert_allclose(KINEMATICS.jacobian(arm)[:3] @ change, moved, atol=1e-8)


def test_actions_survive_the_way_to_the_hand_frame_and_back(batch):
    there = to_hand_frame(batch["actions"], batch["hand_position"], batch["hand_rotation"])
    back = to_world_frame(there, batch["hand_position"], batch["hand_rotation"])
    torch.testing.assert_close(back, batch["actions"], atol=1e-5, rtol=0)
    # An action that asks for the present pose is no motion at all.
    poses = zip(batch["hand_position"], batch["hand_rotation"])
    here = torch.stack([torch.as_tensor(encode_action(p, r, np.zeros(6))) for p, r in poses])
    still = to_hand_frame(here[:, None], batch["hand_position"], batch["hand_rotation"])[:, 0]
    nothing = torch.tensor([0.0, 0, 0, 1, 0, 0, 0, 1, 0]).expand(len(still), 9)
    torch.testing.assert_close(still[:, :9], nothing, atol=1e-5, rtol=0)


def test_rotations_match_mujoco():
    turn = torch.tensor([[0.3, -0.5, 0.8]])
    angle = turn.norm()
    quaternion = torch.cat([torch.cos(angle / 2)[None], torch.sin(angle / 2) * turn[0] / angle])[None]
    expected = np.empty(9)
    mujoco.mju_quat2Mat(expected, quaternion[0].double().numpy())
    np.testing.assert_allclose(quaternion_to_matrix(quaternion)[0].flatten(), expected, atol=1e-6)
    np.testing.assert_allclose(rotation_from_vector(turn)[0].flatten(), expected, atol=1e-6)


def test_disturbance_moves_hand_and_held_object_together_but_not_the_target(batch):
    torch.manual_seed(0)
    begin = len(torch.zeros(sum(list(STATE_SIZES.values())[:4])))
    batch["state"][::2, begin : begin + 3] = 1.0  # every second hand holds something
    moved = disturb(batch, 0.01)
    assert torch.equal(moved["actions"], batch["actions"])
    for i in range(len(batch["state"])):
        position, rotation = KINEMATICS.pose(moved["state"][i, :7])
        np.testing.assert_allclose(moved["hand_position"][i], position, atol=1e-3)
        np.testing.assert_allclose(moved["hand_rotation"][i], rotation, atol=2e-3)
    model = ActionTransformer(CONFIG, ENCODER.size)
    seen, before = model.values(moved)["object"][:, 3:], model.values(batch)["object"][:, 3:]
    torch.testing.assert_close(seen[::2], before[::2], atol=1e-3, rtol=0)
    assert torch.equal(moved["object_pose"][1::2], batch["object_pose"][1::2])


def test_the_model_ignores_copies_after_the_end(samples):
    torch.manual_seed(0)
    model = ActionTransformer(CONFIG, ENCODER.size).eval()
    batch = torch.utils.data.default_collate([samples[i] for i in range(16, 24)])
    changed = {**batch, "actions": torch.where(batch["is_real"][..., None], batch["actions"], torch.tensor(9.0))}
    assert model.loss(batch).item() == model.loss(changed).item()


def test_training_logs_saves_and_continues(samples, tmp_path):
    folder = tmp_path / "run"
    half = copy.deepcopy(CONFIG)
    trainer = Trainer(folder, half, samples, samples, ENCODER.size, "cpu")
    before = trainer.validate()[0]
    trainer._settings = {**half["training"], "steps": 10}
    trainer.run()
    again = Trainer(folder, half, samples, samples, ENCODER.size, "cpu")
    assert again.step == 10
    again.run()

    description = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert description["parameters"] == sum(p.numel() for p in again.model.parameters())
    assert len(description["git_commit"]) == 40 and description["config"] == half
    with (folder / "training.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["step"]) for row in rows] == [5, 10, 15, 20]
    assert all(float(row["samples_per_s"]) > 0 and float(row["learning_rate"]) >= 0 for row in rows)
    with (folder / "validation.csv").open(encoding="utf-8") as file:
        losses = [float(row["loss"]) for row in csv.DictReader(file)]
    assert len(losses) == 2 and losses[-1] < before
    model, config, step = load_model(folder / "checkpoints" / "step_000020.pt")
    assert step == 20 and config == half
    other = copy.deepcopy(CONFIG)
    other["model"]["width"] = 64
    with pytest.raises((ValueError, RuntimeError)):
        Trainer(folder, other, samples, samples, ENCODER.size, "cpu")


class FixedModel:
    """Answers with chunks whose values tell when they were made."""

    action_count, uses_exact_poses, cameras = 3, False, ()

    def __init__(self):
        self.calls = 0

    def predict(self, batch):
        self.calls += 1
        return torch.full((1, 3, ACTION_SIZE), float(self.calls))


def test_overlapping_chunks_are_averaged_with_less_weight_for_older_ones():
    policy = Policy(FixedModel(), {"execution": {"older_weight": 0.5}}, ENCODER)
    observation = {name: np.zeros(size, np.float32) for name, size in STATE_SIZES.items()}
    with pytest.raises(RuntimeError, match="start"):
        policy.act(observation)
    policy.start("tidy", None, None)
    values = [policy.act(observation)[0] for _ in range(4)]
    assert values == pytest.approx([1.0, (2 + 0.5) / 1.5, (3 + 1 + 0.25) / 1.75, (4 + 1.5 + 0.5) / 1.75])
    policy.start("tidy", None, None)
    assert policy.act(observation)[0] == 5.0


def test_a_prediction_can_be_used_for_several_steps():
    policy = Policy(FixedModel(), {"execution": {"older_weight": 0.0, "predict_every": 2}}, ENCODER)
    observation = {name: np.zeros(size, np.float32) for name, size in STATE_SIZES.items()}
    policy.start("tidy", None, None)
    assert [policy.act(observation)[0] for _ in range(5)] == [1, 1, 2, 2, 3]
    with pytest.raises(ValueError, match="predict_every"):
        Policy(FixedModel(), {"execution": {"older_weight": 0.0, "predict_every": 4}}, ENCODER)


def test_the_hand_is_kept_above_the_lowest_height():
    execution = {"older_weight": 0.0, "min_hand_height_m": 2.5}
    policy = Policy(FixedModel(), {"execution": execution}, ENCODER)
    observation = {name: np.zeros(size, np.float32) for name, size in STATE_SIZES.items()}
    policy.start("tidy", None, None)
    actions = [policy.act(observation) for _ in range(3)]
    assert [action[2] for action in actions] == [2.5, 2.5, 3.0]
    assert [action[0] for action in actions] == [1.0, 2.0, 3.0]


def test_exact_poses_are_refused_by_models_that_were_trained_without_them():
    policy = Policy(FixedModel(), {"execution": {"older_weight": 0.5}}, ENCODER)
    policy.start("tidy", None, None)
    observation = {name: np.zeros(size, np.float32) for name, size in STATE_SIZES.items()}
    with pytest.raises(ValueError, match="must not get"):
        policy.act(observation, np.zeros(7))


def test_a_scene_runs_to_its_end_and_gives_a_complete_row():
    configs = {name: load(name) for name in CONFIG_NAMES}
    configs["observation"] = {"cameras": {}}
    configs["tasks"]["run"]["time_limit_s"] = 1.0
    env = BenchEnv(configs)
    torch.manual_seed(0)
    model = ActionTransformer(CONFIG, ENCODER.size).eval()
    try:
        result = run_scene(env, Policy(model, CONFIG, ENCODER), 1, "fetch")
    finally:
        env.close()
    row = result["row"]
    assert row["steps"] <= 10 and not row["success"] and row["cause"]
    assert all(len(values) == row["steps"] for values in result["course"].values())


def test_causes():
    info = {"success": False, "failure": "", "collisions": []}
    assert find_cause({**info, "success": True}, True) == ""
    assert find_cause({**info, "collisions": ["a and b"], "failure": "nut tipped over"}, True) == "collision"
    assert find_cause({**info, "failure": "nut was moved, but not named"}, False) == "wrong object"
    assert find_cause({**info, "failure": "timeout"}, False) == "not picked up"
    assert find_cause({**info, "failure": "timeout"}, True) == "not placed"
    assert find_cause(info, True) == "too fast"


def test_evaluation_scenes_are_not_in_the_dataset():
    dataset = load("dataset")
    seeds = evaluation_seeds(dataset, CONFIG, "validation", 50)
    first = dataset["splits"]["validation"]["first_seed"]
    assert seeds[0] >= first + 10000 and seeds[-1] < first + dataset["splits"]["validation"]["max_commands"]


@pytest.fixture(scope="module")
def image_samples(tmp_path_factory):
    path = tmp_path_factory.mktemp("images") / "train.h5"
    rng = np.random.default_rng(0)
    sizes = IMAGE_CONFIG["cameras"].items()
    images = {
        name: [encode_image(rng.integers(0, 255, (h, w, 3), np.uint8), quality=90) for _ in range(24)]
        for name, (w, h) in sizes
    }
    with EpisodeWriter(path, {}) as writer:
        writer.add(1, {"problem": ""}, [made_up_episode(1, images=images)])
    return PolicySamples(path, IMAGE_CONFIG, ENCODER)


def test_the_cameras_of_the_config_match_the_environment():
    cameras = load("observation")["cameras"]
    assert load("policy_fetch")["cameras"] == {name: view["image_size"] for name, view in cameras.items()}


def test_an_image_policy_never_gets_exact_poses(image_samples):
    sample = image_samples[0]
    assert set(sample) - set(image_samples.numbers(0)) == set(IMAGE_CONFIG["cameras"])
    assert not any("pose" in name for name in sample)
    model = ActionTransformer(IMAGE_CONFIG, ENCODER.size)
    assert not any("object" in name for name in model.state_dict())
    # Even a pose that slips into the batch changes nothing.
    batch = torch.utils.data.default_collate([sample])
    model.eval()
    torch.testing.assert_close(model(batch), model({**batch, "object_pose": torch.ones(1, 7)}), rtol=0, atol=0)
    with pytest.raises(ValueError, match="must not get exact"):
        ActionTransformer({**IMAGE_CONFIG, "exact_poses": True}, ENCODER.size)
    policy = Policy(model, IMAGE_CONFIG, ENCODER)
    policy.start("fetch", "nut", "hand_over_zone")
    with pytest.raises(ValueError, match="must not get"):
        policy.act({}, np.zeros(7))


def test_the_policy_answers_to_both_images_and_to_the_command(image_samples):
    torch.manual_seed(0)
    model = ActionTransformer(IMAGE_CONFIG, ENCODER.size).eval()
    batch = torch.utils.data.default_collate([image_samples[0]])
    answer = model(batch)
    for name in IMAGE_CONFIG["cameras"]:
        assert not torch.allclose(answer, model({**batch, name: 255 - batch[name]}))
    assert not torch.allclose(answer, model({**batch, "command": 1 - batch["command"]}))


def test_image_encoder_checks_sizes():
    encoder = ImageEncoder({"wrist_cam": (32, 16)}, 8)
    assert encoder({"wrist_cam": torch.zeros(2, 16, 32, 3, dtype=torch.uint8)}).shape == (2, 2, 8)
    with pytest.raises(ValueError, match="16 x 32"):
        encoder({"wrist_cam": torch.zeros(2, 32, 16, 3)})
    with pytest.raises(ValueError, match="multiple"):
        ImageEncoder({"wrist_cam": (30, 16)}, 8)


def test_image_changes_shift_whole_images_and_stay_in_range():
    torch.manual_seed(0)
    ramp = (torch.arange(16)[:, None] * 10 + torch.arange(16)).expand(6, 16, 16)
    image = ramp[..., None].expand(6, 16, 16, 3).to(torch.uint8)
    config = {"shift_pixels": {"cam": 2}, "brightness": 0.0, "contrast": 0.0}
    moved = vary_images({"cam": image, "other": image}, config)
    assert moved["other"] is image
    # Inside the borders, a shift changes the ramp by the same amount everywhere.
    change = (moved["cam"] - image.float())[:, 2:-2, 2:-2]
    torch.testing.assert_close(change, change[:, :1, :1, :1].expand_as(change), atol=1e-3, rtol=0)
    assert len(change[:, 0, 0, 0].round().unique()) > 1 and change.abs().max() <= 22.01
    bright = vary_images({"cam": image}, {**config, "brightness": 0.9, "contrast": 0.9})["cam"]
    assert bright.min() >= 0 and bright.max() <= 255


def test_training_with_images_runs_and_the_result_solves_steps(image_samples, tmp_path):
    trainer = Trainer(tmp_path, IMAGE_CONFIG, image_samples, image_samples, ENCODER.size, "cpu")
    trainer.run()
    model, config, _ = load_model(tmp_path / "checkpoints" / "step_000004.pt")
    configs = {name: load(name) for name in CONFIG_NAMES}
    configs["tasks"]["run"]["time_limit_s"] = 1.0
    env = BenchEnv(configs)
    try:
        assert run_scene(env, Policy(model, config, ENCODER), 1, "fetch")["row"]["steps"] >= 1
    finally:
        env.close()
    noisy = {**IMAGE_CONFIG, "training": {**IMAGE_CONFIG["training"], "joint_noise_rad": 0.01}}
    with pytest.raises(ValueError, match="joint noise"):
        Trainer(tmp_path / "other", noisy, image_samples, image_samples, ENCODER.size, "cpu")
