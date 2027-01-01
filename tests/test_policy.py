"""Samples, model, training and execution of the learned policy, on small made-up data."""

import copy
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from rivet.control import HandKinematics
from rivet.data import DemonstrationDataset, Episode, EpisodeWriter
from rivet.envs import ACTION_SIZE, CONFIG_NAMES, STATE_SIZES, BenchEnv, encode_action
from rivet.policy.evaluation import evaluation_seeds, find_cause, measure_jerk, run_scene
from rivet.policy.execution import Eyes, Policy, load_eyes, load_model
from rivet.policy.geometry import quaternion_to_matrix, rotation_from_vector, to_hand_frame, to_world_frame
from rivet.policy.finder_training import build_finder
from rivet.policy.images import ObjectFinder
from rivet.policy.model import ActionTransformer, blur, disturb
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
IMAGE_CONFIG = load("policy_images")
IMAGE_CONFIG["model"].update(CONFIG["model"])
IMAGE_CONFIG["training"].update(CONFIG["training"] | {"steps": 4, "save_every": 4, "validate_every": 4})
FINDER_CONFIG = load("finder")
SYMMETRY = FINDER_CONFIG["symmetry"]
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


POSE = np.array([0.1, 0.4, 0.0, 1.0, 0.0, 0.0, 0.0])


class FixedModel:
    """Answers with chunks whose values tell when they were made."""

    action_count, uses_exact_poses = 3, True

    def __init__(self):
        self.calls = 0

    def predict(self, batch):
        self.calls += 1
        return torch.full((1, 3, ACTION_SIZE), float(self.calls))


def test_overlapping_chunks_are_averaged_with_less_weight_for_older_ones():
    policy = Policy(FixedModel(), {"execution": {"older_weight": 0.5}}, ENCODER)
    observation = {name: np.zeros(size, np.float32) for name, size in STATE_SIZES.items()}
    with pytest.raises(RuntimeError, match="start"):
        policy.act(observation, POSE)
    policy.start("tidy", None, None)
    values = [policy.act(observation, POSE)[0] for _ in range(4)]
    assert values == pytest.approx([1.0, (2 + 0.5) / 1.5, (3 + 1 + 0.25) / 1.75, (4 + 1.5 + 0.5) / 1.75])
    policy.start("tidy", None, None)
    assert policy.act(observation, POSE)[0] == 5.0


def test_a_prediction_can_be_used_for_several_steps():
    policy = Policy(FixedModel(), {"execution": {"older_weight": 0.0, "predict_every": 2}}, ENCODER)
    observation = {name: np.zeros(size, np.float32) for name, size in STATE_SIZES.items()}
    policy.start("tidy", None, None)
    assert [policy.act(observation, POSE)[0] for _ in range(5)] == [1, 1, 2, 2, 3]
    with pytest.raises(ValueError, match="predict_every"):
        Policy(FixedModel(), {"execution": {"older_weight": 0.0, "predict_every": 4}}, ENCODER)


def test_the_hand_is_kept_above_the_lowest_height():
    execution = {"older_weight": 0.0, "min_hand_height_m": 2.5}
    policy = Policy(FixedModel(), {"execution": execution}, ENCODER)
    observation = {name: np.zeros(size, np.float32) for name, size in STATE_SIZES.items()}
    policy.start("tidy", None, None)
    actions = [policy.act(observation, POSE) for _ in range(3)]
    assert [action[2] for action in actions] == [2.5, 2.5, 3.0]
    assert [action[0] for action in actions] == [1.0, 2.0, 3.0]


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


def test_jerk_of_a_swinging_joint():
    times = np.arange(0, 20, 0.002)
    speeds = np.stack([0.5 * np.sin(2 * times), np.zeros_like(times)], axis=1)
    rms, high = measure_jerk(speeds, 0.002)  # the jerk is 0.5 * 2**2 * sin, in one of two joints
    assert rms == pytest.approx(2 / np.sqrt(2) / np.sqrt(2), rel=0.02)
    assert high == pytest.approx(2, rel=0.02)
    assert measure_jerk(np.full((500, 7), 0.3), 0.002) == pytest.approx((0, 0), abs=1e-6)
    with pytest.raises(ValueError):
        measure_jerk(speeds[:2], 0.002)


def test_final_test_uses_free_test_scenes_and_the_fixed_targets():
    final = load("final_test")
    seeds = evaluation_seeds(load("dataset"), CONFIG, "test", final["scenes"])
    assert seeds == range(final["first_seed"], final["first_seed"] + 100) == range(3050000, 3050100)
    assert final["targets"] == {"fetch": 0.90, "sort": 0.80, "tidy": 0.70}
    dataset = load("dataset")["splits"]
    assert final["rehearsal_first_seed"] < dataset["test"]["first_seed"]


def test_evaluation_scenes_are_not_in_the_dataset():
    dataset = load("dataset")
    seeds = evaluation_seeds(dataset, CONFIG, "validation", 50)
    first = dataset["splits"]["validation"]["first_seed"]
    assert seeds[0] >= first + 10000 and seeds[-1] < first + dataset["splits"]["validation"]["max_commands"]


def test_other_validation_scenes_can_be_chosen_but_no_test_scenes():
    dataset = load("dataset")
    first = evaluation_seeds(dataset, CONFIG, "validation", 1)[0]
    test_first = evaluation_seeds(dataset, CONFIG, "test", 1)[0]
    assert evaluation_seeds(dataset, CONFIG, "validation", 5, first + 700) == range(first + 700, first + 705)
    for split, seed in (("validation", first - 1), ("validation", test_first), ("test", test_first + 700)):
        with pytest.raises(ValueError):
            evaluation_seeds(dataset, CONFIG, split, 5, seed)


@pytest.fixture(scope="module")
def image_samples(tmp_path_factory):
    path = tmp_path_factory.mktemp("images") / "train.h5"
    with EpisodeWriter(path, {}) as writer:
        for seed in range(4):
            writer.add(seed, {"problem": ""}, [made_up_episode(seed)])
    rng = np.random.default_rng(0)
    names = DemonstrationDataset(path, 1, cameras=()).names
    return PolicySamples(path, IMAGE_CONFIG, ENCODER, {name: made_up_move(rng) for name in names}, SYMMETRY)


def made_up_move(rng, follows_recording=True):
    return {
        "estimates": rng.uniform(0.1, 0.5, (24, 7)).astype(np.float32),
        "slot": rng.uniform(-0.4, 0.4, 3),
        "follows_recording": np.array(follows_recording),
    }


def test_moves_with_another_object_are_left_out(tmp_path):
    with EpisodeWriter(tmp_path / "train.h5", {}) as writer:
        for seed in range(3):
            writer.add(seed, {"problem": ""}, [made_up_episode(seed)])
    rng = np.random.default_rng(0)
    names = DemonstrationDataset(tmp_path / "train.h5", 1, cameras=()).names
    moves = {name: made_up_move(rng, number != 1) for number, name in enumerate(names)}
    samples = PolicySamples(tmp_path / "train.h5", IMAGE_CONFIG, ENCODER, moves, SYMMETRY)
    assert len(samples) == 48 and samples.left_out == 1
    np.testing.assert_array_equal(samples[24]["estimate"], moves[names[2]]["estimates"][0])
    np.testing.assert_allclose(samples[24]["slot"], moves[names[2]]["slot"], rtol=1e-6)
    del moves[names[0]]
    with pytest.raises(ValueError, match="find_objects"):
        PolicySamples(tmp_path / "train.h5", IMAGE_CONFIG, ENCODER, moves, SYMMETRY)


def test_the_model_reads_the_slot(image_samples):
    batch = torch.utils.data.default_collate([image_samples[0]])
    other = {**batch, "slot": batch["slot"] + 0.1}
    for use in (True, False):
        model = ActionTransformer({**IMAGE_CONFIG, "use_slot": use}, ENCODER.size).eval()
        assert torch.equal(model(batch), model(other)) != use


def new_finders():
    torch.manual_seed(0)
    kinds, channels = tuple(SYMMETRY), [8, 8, 8, 8]
    states = {}
    for camera in IMAGE_CONFIG["finders"]:
        states[camera] = {"kinds": kinds, "channels": channels, "model": ObjectFinder(kinds, channels).state_dict()}
    return states


def eyes_of(states):
    """Eyes that believe everything. Finders without training are never sure, so they would be ignored."""
    config = copy.deepcopy(FINDER_CONFIG)
    for camera in states:
        config["tracker"][camera].update(min_confidence=0.0, min_weight=0.0)
    return Eyes({c: build_finder(state) for c, state in states.items()}, config, load("observation"), load("tasks"))


def test_an_image_policy_never_gets_exact_poses(image_samples):
    sample = image_samples[0]
    assert "object_pose" not in sample
    model = ActionTransformer(IMAGE_CONFIG, ENCODER.size).eval()
    # Even a pose that slips into the batch changes nothing.
    batch = torch.utils.data.default_collate([sample])
    torch.testing.assert_close(model(batch), model({**batch, "object_pose": torch.ones(1, 7)}), rtol=0, atol=0)
    policy = Policy(model, IMAGE_CONFIG, ENCODER, eyes=eyes_of(new_finders()))
    policy.start("fetch", "nut", "hand_over_zone")
    with pytest.raises(ValueError, match="must not get"):
        policy.act({}, POSE)
    with pytest.raises(ValueError, match="either"):
        Policy(model, IMAGE_CONFIG, ENCODER)
    with pytest.raises(ValueError, match="either"):
        PolicySamples(Path("unused.h5"), CONFIG, ENCODER, {}, SYMMETRY)


def test_the_policy_acts_the_same_when_only_the_simulator_knows_that_an_object_moved():
    """The proof on the running policy: same images, joints, touch and command, but other exact poses."""
    configs = {name: load(name) for name in CONFIG_NAMES}
    env = BenchEnv(configs)
    try:
        observation, _ = env.reset(seed=3, options={"task": "fetch"})
        model = ActionTransformer(IMAGE_CONFIG, ENCODER.size).eval()
        policy = Policy(model, IMAGE_CONFIG, ENCODER, eyes=eyes_of(new_finders()))
        command = env.scene.command
        answers = []
        for shift in (0.0, 0.1):
            for name in env.robot.objects:
                env.robot.data.joint(f"{name}_free").qpos[:2] += shift
            policy.start(command.task, command.kind, command.place)
            answers.append(policy.act(observation))
        np.testing.assert_array_equal(*answers)
        dark = {name: np.zeros_like(v) if v.dtype == np.uint8 else v for name, v in observation.items()}
        policy.start(command.task, command.kind, command.place)
        assert not np.array_equal(policy.act(dark), answers[0])
    finally:
        env.close()


def test_without_speeds_the_model_does_not_read_them(image_samples):
    model = ActionTransformer({**IMAGE_CONFIG, "use_speeds": False}, ENCODER.size).eval()
    batch = torch.utils.data.default_collate([image_samples[0]])
    begin = STATE_SIZES["arm_positions_rad"]
    fast = batch["state"].clone()
    fast[:, begin : begin + STATE_SIZES["arm_speeds_rad_s"]] = 5.0
    begin += STATE_SIZES["arm_speeds_rad_s"] + STATE_SIZES["hand_positions_rad"]
    fast[:, begin : begin + STATE_SIZES["hand_speeds_rad_s"]] = 5.0
    assert torch.equal(model(batch), model({**batch, "state": fast}))


def test_without_confidence_the_model_does_not_read_it(image_samples):
    batch = torch.utils.data.default_collate([image_samples[0]])
    other = batch["estimate"].clone()
    other[:, 5:] = 0.0
    for use, same in ((False, True), (True, False)):
        model = ActionTransformer({**IMAGE_CONFIG, "use_confidence": use}, ENCODER.size).eval()
        assert torch.equal(model(batch), model({**batch, "estimate": other})) == same
    assert not IMAGE_CONFIG["use_confidence"]


def test_early_steps_weigh_more(image_samples):
    first = IMAGE_CONFIG["training"]["first_steps"]
    weights = [float(image_samples[i]["weight"]) for i in range(24)]
    assert weights == [first["weight"]] * first["count"] + [1.0] * (24 - first["count"])


def test_estimates_move_with_a_held_object_and_are_blurred(image_samples):
    torch.manual_seed(0)
    batch = torch.utils.data.default_collate([image_samples[i] for i in range(0, 96, 7)])
    begin = sum(list(STATE_SIZES.values())[:4])
    batch["state"][::2, begin : begin + 3] = 1.0
    batch["estimate"][:, 3:5] = torch.tensor([1.0, 0.0])
    batch["symmetry"][:] = 2.0
    moved = disturb(batch, 0.01)
    assert torch.equal(moved["estimate"][1::2], batch["estimate"][1::2])
    model = ActionTransformer(IMAGE_CONFIG, ENCODER.size)
    seen, before = model.values(moved)["object"][:, 3:], model.values(batch)["object"][:, 3:]
    torch.testing.assert_close(seen[::2], before[::2], atol=5e-3, rtol=0)
    blurred = blur(batch, 0.002, 0.05)["estimate"]
    assert 0 < (blurred[:, :2] - batch["estimate"][:, :2]).abs().max() < 0.01
    torch.testing.assert_close(blurred[:, 3:5].norm(dim=-1), torch.ones(len(blurred)))
    assert torch.equal(blurred[:, [2, 5, 6]], batch["estimate"][:, [2, 5, 6]])


def test_an_image_run_keeps_its_finders_and_runs_in_a_scene(image_samples, tmp_path):
    states = new_finders()
    Trainer(tmp_path, IMAGE_CONFIG, image_samples, image_samples, ENCODER.size, "cpu", finders=states).run()
    path = tmp_path / "checkpoints" / "step_000004.pt"
    model, config, _ = load_model(path)
    configs = {name: load(name) for name in CONFIG_NAMES}
    configs["tasks"]["run"]["time_limit_s"] = 1.0
    env = BenchEnv(configs)
    try:
        eyes = load_eyes(path, FINDER_CONFIG, configs["observation"], configs["tasks"])
        policy = Policy(model, config, ENCODER, eyes=eyes)
        for task in ("fetch", "sort", "tidy"):
            row = run_scene(env, policy, 1, task)["row"]
            assert row["steps"] >= 1 and row["placed"] <= row["named"]
    finally:
        env.close()
