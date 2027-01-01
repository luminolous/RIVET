"""The pilot study R1: wrong readings, the three runs, its rules for runs, and the analysis on made-up numbers."""

import copy
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
stats = pytest.importorskip("scipy.stats")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "research"))

import analyse_stage_a as analysis
import offline_measures
import study as rules
from evaluate_study import run_start
from response import check_instrument, resampled, response
from run_checks import judge_check_2
from sight import WrongSight, direction_bank, scene_direction, shift_far
from train_study import StudySamples, StudyTrainer

from rivet.control import HandKinematics
from rivet.data import Episode, EpisodeWriter
from rivet.envs import CONFIG_NAMES, STATE_SIZES, BenchEnv, encode_action
from rivet.policy.execution import Policy
from rivet.policy.model import ActionTransformer
from rivet.policy.samples import CommandEncoder
from rivet.tasks import load_layout

STUDY = rules.study()
TASKS = rules.load_config("tasks")
ENCODER = CommandEncoder(load_layout(TASKS))
KINEMATICS = HandKinematics()
READY = np.array([0.0, 0.6, 0.0, 1.5, 0.0, 1.04, 0.0])
SPEEDS = [*range(7, 14), *range(20, 26)]  # arm and hand speeds in the joined state


def small_config(error_m=0.04, use_speeds=True, seed=0, steps=3):
    config = rules.policy_config(error_m, use_speeds, seed)
    config["model"].update(width=32, heads=2, encoder_layers=1, decoder_layers=1)
    config["training"].update(
        steps=steps, batch_size=16, warmup_steps=1, log_every=1, validate_every=steps, save_every=steps
    )
    return config


def made_up_move(seed, length=24):
    """The hand moves to an object in a straight line in joint space. It is near at the end only."""
    rng = np.random.default_rng(seed)
    arms = READY + np.linspace(0, 1, length)[:, None] * rng.uniform(-0.5, 0.5, 7)
    state = {name: rng.normal(size=(length, size)).astype(np.float32) for name, size in STATE_SIZES.items()}
    state["arm_positions_rad"] = arms.astype(np.float32)
    poses = np.zeros((length, 1, 7), np.float32)
    poses[:, 0] = [*KINEMATICS.pose(arms[-1])[0], 1, 0, 0, 0]
    return Episode(
        info={"seed": seed, "move": 0, "task": "fetch", "command_kind": "nut", "command_place": "hand_over_zone",
              "object": "nut", "kind": "nut", "place": "hand_over_zone", "objects": ["nut"]},
        actions=np.stack([encode_action(*KINEMATICS.pose(arm), np.zeros(6)) for arm in [*arms[1:], arms[-1]]]),
        state=state,
        images={},
        object_poses=poses,
    )  # fmt: skip


@pytest.fixture(scope="module")
def moves_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("moves") / "moves.h5"
    with EpisodeWriter(path, {}) as writer:
        for seed in range(12):
            writer.add(seed, {"problem": ""}, [made_up_move(seed)])
    return path


def make_trainer(moves_file, folder, **condition):
    config = small_config(**condition)
    samples = StudySamples(moves_file, config, ENCODER)
    return StudyTrainer(folder, config, samples, samples, ENCODER.size)


# The plan and its config


def test_the_config_says_what_the_plan_says():
    plan = (rules.REPOSITORY / "docs" / "research" / "R1_pilot.md").read_text(encoding="utf-8")
    for name in ("stage_a", "check_2", "check_1"):
        seeds = rules.unused_seeds(STUDY["scene_sets"][name])
        assert f"{seeds.start}–{seeds.stop - 1}" in plan
    seeds = rules.unused_seeds(STUDY["recordings"])
    assert f"{seeds.start}–{seeds.stop - 1}" in plan
    assert STUDY["conditions"] == {"error_m": [0.0, 0.04], "use_speeds": [False, True], "seeds": [0, 1, 2, 3, 4]}
    assert STUDY["correction"]["step"] == 5 and STUDY["correction"]["measured_step"] == 10
    released, ours = rules.load_config("policy_fetch_exact"), STUDY["policy"]
    assert ours["execution"] == released["execution"] and ours["training"]["joint_noise_rad"] == 0.0


def test_no_two_sets_of_scenes_share_a_seed():
    sets = [*STUDY["scene_sets"].values(), STUDY["recordings"]]
    seeds = [seed for entry in sets for seed in rules.unused_seeds(entry)]
    assert len(seeds) == len(set(seeds))
    stage_b_and_reserve = {*range(2070300, 2070400), *range(3091000, 3092000)}
    assert not stage_b_and_reserve & set(seeds)


@pytest.mark.parametrize("first, count", [(2050850, 1), (1999990, 20), (3050099, 1), (1000000, 600), (2060000, 200)])
def test_used_scenes_are_refused(first, count):
    with pytest.raises(ValueError, match="overlap the used ones"):
        rules.unused_seeds({"first_seed": first, "count": count})


def test_results_never_leave_their_folder(tmp_path):
    root = rules.RESULTS.resolve()
    assert rules.results_folder("a", "x").is_relative_to(root)
    assert rules.results_folder("a", "x", trial=True).parent.parent.name == "trial"
    for parts in (("..", "..", "runs", "all_images"), (str(tmp_path),)):
        with pytest.raises(ValueError, match="outside"):
            rules.results_folder(*parts)


def test_only_the_right_branch_and_committed_code_may_run():
    branch = "study/proprioception-shortcut"
    rules.check_repository(trial=False, branch=branch, changes="")
    rules.check_repository(trial=True, branch=branch, changes=" M x.py")
    with pytest.raises(SystemExit, match="commit these changes"):
        rules.check_repository(trial=False, branch=branch, changes=" M x.py")
    with pytest.raises(SystemExit, match="active branch"):
        rules.check_repository(trial=True, branch="main", changes="")


# The error in training


def test_the_offset_has_the_right_length_and_ends_near_the_object():
    pose = torch.tensor([[0.1, 0.4, 0.0, 1, 0, 0, 0]]).repeat(3, 1)
    hand = pose[:, :3] + torch.tensor([[0, 0, 0.121], [0, 0, 0.119], [0.1, 0.1, 0.0]])
    offset = torch.tensor([[0.0, 0.04]]).repeat(3, 1)
    read = shift_far(pose, hand, offset, 0.12)
    torch.testing.assert_close((read - pose)[:, :2], torch.tensor([[0, 0.04], [0, 0], [0, 0.04]]))
    assert torch.equal(read[:, 2:], pose[:, 2:])


def test_without_an_error_the_policy_reads_the_exact_pose(moves_file, tmp_path):
    trainer = make_trainer(moves_file, tmp_path / "run", error_m=0.0)
    samples = StudySamples(moves_file, small_config(error_m=0.0), ENCODER)
    batch = torch.utils.data.default_collate([samples[i] for i in range(0, len(samples), 3)])
    assert torch.equal(trainer._wrong(batch, trainer._banks[0])["object_pose"], batch["object_pose"])


def test_the_error_is_constant_within_a_move_and_varies_between_passes(moves_file, tmp_path):
    trainer = make_trainer(moves_file, tmp_path / "run")
    samples = StudySamples(moves_file, small_config(), ENCODER)
    batch = torch.utils.data.default_collate([samples[i] for i in range(len(samples))])
    offset = (trainer._wrong(batch, trainer._banks[0], fixed=True)["object_pose"] - batch["object_pose"])[:, :2]
    far = (batch["hand_position"] - batch["object_pose"][:, :3]).norm(dim=-1) > 0.12
    assert far.any() and (~far).any()
    assert not offset[~far].any()
    torch.testing.assert_close(offset[far].norm(dim=-1), torch.full((int(far.sum()),), 0.04), atol=1e-6, rtol=0)
    for move in range(12):
        mine = offset[far & (batch["move"] == move)]
        torch.testing.assert_close(mine, mine[:1].expand_as(mine), atol=1e-6, rtol=0)
    assert len(offset[far].mul(1e5).round().unique(dim=0)) == len(batch["move"][far].unique())
    passes = [trainer._wrong(batch, trainer._banks[0])["object_pose"] for _ in range(2)]
    assert not torch.equal(*passes)


def test_all_conditions_of_a_seed_get_the_same_batches_and_directions(moves_file, tmp_path):
    seen = {}
    conditions = [*product((0.0, 0.04), (False, True), (0,)), (0.04, True, 1)]
    for error_m, use_speeds, seed in conditions:
        trainer = make_trainer(
            moves_file, tmp_path / f"{error_m}_{use_speeds}_{seed}", error_m=error_m, use_speeds=use_speeds, seed=seed
        )
        batches, picks, plain = [], [], trainer._batches

        def noted(plain=plain, trainer=trainer, batches=batches, picks=picks):
            for batch in plain():
                batches.append(batch)
                picks.append(trainer._picks.get_state())
                yield batch

        trainer._batches = noted
        scale = trainer.model.action_mean.clone()
        trainer.run()
        seen[error_m, use_speeds, seed] = batches, picks, scale
    first, picks, scale = seen[0.0, False, 0]
    for condition in conditions[1:4]:
        others, other_picks, other_scale = seen[condition]
        assert len(others) == len(first) == 3 and torch.equal(scale, other_scale)
        for one, other, pick, other_pick in zip(first, others, picks, other_picks, strict=True):
            assert torch.equal(one["state"], other["state"]) and torch.equal(one["move"], other["move"])
            assert torch.equal(pick, other_pick)
    assert torch.equal(seen[0.04, False, 0][0][0]["object_pose"], seen[0.04, True, 0][0][0]["object_pose"])
    assert not torch.equal(first[0]["state"], seen[0.04, True, 1][0][0]["state"])


def test_a_run_is_never_continued_or_overwritten(moves_file, tmp_path):
    make_trainer(moves_file, tmp_path / "run").run()
    with pytest.raises(SystemExit, match="exists already"):
        make_trainer(moves_file, tmp_path / "run")


def test_directions_do_not_depend_on_anything_but_seed_and_move():
    bank = direction_bank(3, 5, 64)
    np.testing.assert_allclose(np.linalg.norm(bank, axis=-1), 1, atol=1e-6)
    np.testing.assert_array_equal(bank, direction_bank(3, 5, 64))
    assert not np.allclose(bank, direction_bank(4, 5, 64))


# The three runs


@pytest.fixture(scope="module")
def env():
    configs = {name: rules.load_config(name) for name in CONFIG_NAMES} | {"observation": {"cameras": {}}}
    env = BenchEnv(configs)
    yield env
    env.close()


def make_policy(use_speeds=True, seed=0):
    torch.manual_seed(seed)
    config = small_config(use_speeds=use_speeds)
    model = ActionTransformer(config, ENCODER.size).eval()
    model.action_spread.fill_(0.02)
    return Policy(model, config, ENCODER)


def run_course(env, policy, run, error_m, seed=2079000):
    sight = WrongSight(policy, STUDY, TASKS["scenes"], lambda: None)
    sight.prepare(seed, run, error_m)
    run_start(env, sight, seed, STUDY["correction"]["last_step"])
    return sight.direction, {key: np.array(values) for key, values in sight.course.items()}


@pytest.mark.parametrize("error_m", [0.0, 0.04])
def test_the_reading_improves_by_40_mm_toward_the_object_at_step_5(env, error_m):
    direction, _ = run_course(env, make_policy(), "O", error_m)
    course = {run: run_course(env, make_policy(), run, error_m)[1] for run in "OCN"}
    for run in "OCN":
        assert (course[run]["distance_m"] > 0.12).all() and len(course[run]["hand_m"]) == 15
    offsets = {run: course[run]["offset_m"] for run in "OCN"}
    np.testing.assert_allclose(offsets["O"], np.tile(error_m * direction, (15, 1)), atol=1e-12)
    np.testing.assert_allclose(offsets["N"], np.tile((error_m + 0.04) * direction, (15, 1)), atol=1e-12)
    np.testing.assert_array_equal(offsets["C"][:5], offsets["N"][:5])
    np.testing.assert_array_equal(offsets["C"][5:], offsets["O"][5:])
    np.testing.assert_allclose(offsets["C"][5] - offsets["C"][4], -0.04 * direction, atol=1e-12)
    # The hand cannot react before the reading changes, but does so afterwards.
    np.testing.assert_array_equal(course["C"]["hand_m"][:6], course["N"]["hand_m"][:6])
    assert not np.array_equal(course["C"]["hand_m"][6:], course["N"]["hand_m"][6:])


def test_direction_and_time_are_the_same_for_all_policies(env):
    found = [
        run_course(env, make_policy(use_speeds, seed), "C", error_m)
        for use_speeds, seed, error_m in [(True, 0, 0.0), (False, 1, 0.04)]
    ]
    np.testing.assert_array_equal(found[0][0], found[1][0])
    for _, course in found:
        sizes = np.linalg.norm(course["offset_m"], axis=1)
        assert np.flatnonzero(np.diff(sizes)).tolist() == [4]
    assert not np.allclose(found[0][0], run_course(env, make_policy(), "C", 0.0, seed=2079001)[0])


def test_an_exact_policy_runs_as_if_nothing_was_there(env):
    """Run O without an error equals the released way to run a policy."""
    _, course = run_course(env, make_policy(), "O", 0.0)
    policy, hands = make_policy(), []
    observation, _ = env.reset(seed=2079000, options={"task": "fetch", "mode": "some"})
    command = env.scene.command
    name = next(name for name, kind in env.scene.kinds.items() if kind == command.kind)
    policy.start(command.task, command.kind, command.place)
    for _ in range(15):
        hands.append(KINEMATICS.pose(observation["arm_positions_rad"])[0])
        observation, *_ = env.step(policy.act(observation, env.robot.data.joint(f"{name}_free").qpos.copy()))
    np.testing.assert_array_equal(course["hand_m"], hands)


def test_the_pretended_object_lies_where_objects_are_placed():
    rng = np.random.default_rng(0)
    scenes = TASKS["scenes"]
    low, high = np.array([scenes["area_m"][axis] for axis in "xy"]).T
    nearest, farthest = scenes["radius_range_m"]
    checked = 0
    for seed in range(3000):
        place = rng.uniform(low, high)
        if nearest <= np.linalg.norm(place) <= farthest:
            there = place + 0.04 * scene_direction(seed, place, 0.04, scenes)
            assert (there >= low).all() and (there <= high).all()
            assert nearest <= np.linalg.norm(there) <= farthest
            assert np.linalg.norm(there - place) == pytest.approx(0.04)
            checked += 1
    assert checked > 1000


def test_eyes_get_the_same_shift():
    class Eyes:
        def look(self, observation):
            return {"estimate": np.array([0.1, 0.4, 0, 1, 0, 1, 1], np.float32), "slot": 1}

    class SeeingPolicy:
        uses_exact_poses = False

        def __init__(self):
            self._eyes, self.read = Eyes(), []

        def start(self, *command):
            pass

        def act(self, observation):
            self.read.append(self._eyes.look(observation)["estimate"][:2])

    policy = SeeingPolicy()
    sight = WrongSight(policy, STUDY, TASKS["scenes"], lambda: np.array([0.1, 0.4, 0.0]))
    sight.prepare(1, "C", 0.0)
    sight.start("fetch", "nut", "hand_over_zone")
    still = {name: np.zeros(size, np.float32) for name, size in STATE_SIZES.items()}
    for _ in range(7):
        sight.act(still)
    away = np.linalg.norm(np.array(policy.read) - [0.1, 0.4], axis=1)
    np.testing.assert_allclose(away, [0.04] * 5 + [0.0] * 2, atol=1e-6)


def test_policies_without_speeds_do_not_notice_them(moves_file):
    samples = StudySamples(moves_file, small_config(), ENCODER)
    batch = torch.utils.data.default_collate([samples[i] for i in range(8)])
    other = {**batch, "state": batch["state"].clone()}
    other["state"][:, SPEEDS] += 1.0
    for use_speeds in (False, True):
        torch.manual_seed(0)
        model = ActionTransformer(small_config(use_speeds=use_speeds), ENCODER.size).eval()
        assert torch.equal(model.predict(batch), model.predict(other)) is not use_speeds
        assert offline_measures.model_reads_speeds(model) is use_speeds


# Offline measures


class ReachingModel:
    """Goes to the place it reads, or stays where it is."""

    _columns = range(sum(STATE_SIZES.values()))

    def __init__(self, share):
        self.share = share

    def predict(self, batch):
        target = batch["hand_position"] + self.share * (batch["object_pose"][:, :3] - batch["hand_position"])
        return torch.nn.functional.pad(target, (0, 12))[:, None].expand(-1, 16, -1)


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_the_swap_probe_finds_how_far_a_policy_follows(moves_file, share):
    places = torch.tensor([[x, y, 0.0] for x in (-0.2, 0.2) for y in (0.3, 0.5)])
    batch = {
        "hand_position": torch.tensor([[0.0, 0.3, 0.4]]).repeat(4, 1),
        "object_pose": torch.cat([places, torch.tensor([[1.0, 0, 0, 0]]).repeat(4, 1)], 1),
        "state": torch.zeros(4, sum(STATE_SIZES.values())),
        "actions": torch.nn.functional.pad(places, (0, 12))[:, None].repeat(1, 16, 1),
    }
    directions = torch.tensor([[1.0, 0.0]]).repeat(4, 1)
    result = offline_measures.measure(ReachingModel(share), batch, directions, 0.04, STUDY)
    assert result["swap_followed"] == pytest.approx(share, abs=1e-5)
    assert result["target_error_zero_speeds_mm"] == pytest.approx(result["target_error_mm"])
    if share == 1.0:
        assert result["target_error_mm"] == pytest.approx(40, abs=1e-3)


# The main measure and the checks


def made_up_course(share, scenes=200, noise_m=0.0, seed=0, near=0):
    """Hands that have followed a given share of the correction at step 10, out of 34 mm that are possible."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, scenes)
    direction = np.stack([np.cos(angle), np.sin(angle)], -1)
    steps = np.arange(15)
    base = np.zeros((scenes, 15, 3))
    base[..., 2] = 0.3
    base[..., :2] += rng.normal(0, 0.1, (scenes, 1, 2)) * np.minimum(steps, 10)[:, None] / 10
    possible = 0.034 * np.clip(steps / 10, 0, 1)
    followed = share * 0.034 * np.clip((steps - 5) / 5, 0, 1)
    course = {"seeds": np.arange(scenes)}
    for run, along in {"N": 0 * steps, "O": possible, "C": followed}.items():
        hand = base.copy()
        hand[..., :2] -= direction[:, None] * along[:, None]
        hand[:, 6:, :2] += rng.normal(0, noise_m, (scenes, 9, 2)) if noise_m else 0
        distance = np.full((scenes, 15), 0.2)
        distance[:near, 8] = 0.11
        course |= {f"{run}/hand_m": hand, f"{run}/distance_m": distance, f"{run}/direction": direction}
        course[f"{run}/fastest_rad_s"] = np.full((scenes, 15), 0.8)
    return course


@pytest.mark.parametrize("share", [0.0, 0.6, 1.0])
def test_the_response_is_the_followed_share(share):
    result = response(made_up_course(share))
    assert result["share"][10] == pytest.approx(share, abs=1e-9)
    assert result["possible_m"][10] == pytest.approx(0.034)
    assert np.ptp(resampled(made_up_course(share), 10, 200)) < 1e-9


def test_a_slow_policy_is_not_taken_for_one_that_ignores_the_correction():
    fast, slow = made_up_course(0.6), made_up_course(0.6)
    for run in "OC":
        slow[f"{run}/hand_m"] = slow["N/hand_m"] + 0.7 * (slow[f"{run}/hand_m"] - slow["N/hand_m"])
    assert response(slow)["share"][10] == pytest.approx(response(fast)["share"][10])


def test_the_instrument_check_finds_every_fault():
    good = made_up_course(0.6, scenes=60, noise_m=0.002)
    good["N_again/hand_m"] = good["N/hand_m"].copy()
    good |= {f"N_again/{key}": good[f"N/{key}"] for key in ("distance_m", "fastest_rad_s", "direction")}
    assert all(point["met"] for point in check_instrument(good, STUDY).values())

    def failed(**changes):
        points = check_instrument({**good, **{k.replace("__", "/"): v for k, v in changes.items()}}, STUDY)
        return {name[0] for name, point in points.items() if not point["met"]}

    early = good["C/hand_m"].copy()
    early[3, 4] += 0.001
    assert failed(C__hand_m=early) == {"1"}
    assert failed(N_again__hand_m=good["N/hand_m"] + 0.002) == {"1"}
    slow = good["O/fastest_rad_s"].copy()
    slow[:7, 5] = 0.1
    assert failed(O__fastest_rad_s=slow) == {"2"}
    near = good["C/distance_m"].copy()
    near[:4, 10] = 0.1
    assert failed(C__distance_m=near) == {"3"}
    assert "4" in failed(O__hand_m=good["N/hand_m"] + 0.5 * (good["O/hand_m"] - good["N/hand_m"]))
    assert "5" in {
        name[0] for name, p in check_instrument(made_up_course(0.6, 60, noise_m=0.02), STUDY).items() if not p["met"]
    }


def test_check_2_decides_by_the_rules():
    met = {f"{i} x": {"met": True} for i in range(1, 6)}
    points = {name: met for name in ("exact_speeds", "exact", "wrong")}

    def solved(exact_speeds, exact, wrong, uncorrected):
        runs = {"exact_speeds": (exact_speeds, 50), "exact": (exact, 50), "wrong": (wrong, uncorrected)}
        return {name: {r: dict(enumerate([1] * c + [0] * (100 - c))) for r, c in zip("ON", v)} for name, v in runs.items()}

    result = judge_check_2(solved(60, 40, 30, 20), points, STUDY)
    assert result["joint_error_zero_is_possible"] and result["wrong_level_works"]
    assert result["may_be_called_weak_sight"] and result["harm_can_show"]
    result = judge_check_2(solved(59, 59, 50, 41), points, STUDY)
    assert not result["joint_error_zero_is_possible"]
    assert not result["may_be_called_weak_sight"] and not result["harm_can_show"]
    assert result["wrong_level_works"]  # the lost points alone never stop stage A
    assert not judge_check_2(solved(60, 60, 14, 0), points, STUDY)["wrong_level_works"]
    broken = {**points, "wrong": {**met, "3 x": {"met": False}}}
    assert not judge_check_2(solved(60, 60, 30, 0), broken, STUDY)["wrong_level_works"]


# The analysis


def test_intervals_agree_with_scipy():
    values = [0.1, -0.2, -0.15, 0.0, -0.3]
    ours = analysis.interval(values, 0.95)
    theirs = stats.ttest_1samp(values, 0).confidence_interval(0.95)
    assert (ours["low"], ours["high"]) == pytest.approx((theirs.low, theirs.high))
    low, high = analysis.wilson(20, 100)
    assert (low, high) == pytest.approx((0.1334, 0.2888), abs=1e-3)


def test_the_blocked_analysis_takes_out_what_a_seed_does_to_all_conditions():
    conditions, seeds = np.array([0.5, 0.45, 0.6, 0.3]), np.array([0.2, -0.1, 0.0, 0.3, -0.4])
    result = analysis.blocked_contrasts(conditions[:, None] + seeds, 0.95)
    assert result["at_40"]["mean"] == pytest.approx(-0.3) and result["difference"]["mean"] == pytest.approx(-0.25)
    assert result["at_40"]["high"] - result["at_40"]["low"] == pytest.approx(0, abs=1e-9)
    rng = np.random.default_rng(0)  # the true difference lies in 95% of the intervals
    inside = 0
    for _ in range(2000):
        part = analysis.blocked_contrasts(conditions[:, None] + rng.normal(0, 0.1, (4, 5)), 0.95)["difference"]
        inside += part["low"] <= -0.25 <= part["high"]
    assert inside / 2000 == pytest.approx(0.95, abs=0.02)


OTHER = "Speeds lower success for another reason"
UNCLEAR = "Speeds lower success. Whether a slower reaction is the reason is undecided"
CHECK_2 = {
    "may_be_called_weak_sight": True, "harm_can_show": True, "loss_points": 25.0, "room_for_harm_points": 15.0,
    "joint_error_zero_is_possible": True, "wrong_level_works": True, "exact_level_can_be_measured": True,
}  # fmt: skip
NO_HARM = "Harm undecided"


def made_up_policies(responses, corrected, ordinary=(0.9, 0.9, 0.7, 0.7), spread=0.01, possible=0.85):
    """Numbers of 20 policies, in the order of `CONDITIONS`."""
    policies, rng = {}, np.random.default_rng(1)
    for i, condition in enumerate(analysis.CONDITIONS):
        for seed in STUDY["conditions"]["seeds"]:
            r, c, o = np.array([responses[i], corrected[i], ordinary[i]]) + rng.normal(0, spread, 3)
            c, o = np.clip([c, o], 0, 1)
            policies[condition, seed] = {
                "response": r, "followed_mm": 34 * r, "response_far_only": r, "possible": possible,
                "solved_C": c, "solved_O": o, "scenes_C": 200, "scenes_O": 200,
            }  # fmt: skip
    return policies


@pytest.mark.parametrize(
    "responses, corrected, expected",
    [
        ((0.8, 0.8, 0.8, 0.5), (0.8, 0.8, 0.7, 0.7), ["H1 supported", "H2 supported", "Speeds slow the reaction. Nothing"]),
        ((0.8, 0.8, 0.8, 0.5), (0.8, 0.8, 0.7, 0.5), ["H1 supported", "H2 supported", "Harm at 40 mm, in run C", "H4 supported"]),
        ((0.8, 0.8, 0.8, 0.8), (0.8, 0.8, 0.7, 0.7), ["H1 refuted: no relevant", "H2 supported", NO_HARM]),
        ((0.8, 0.5, 0.8, 0.5), (0.8, 0.8, 0.7, 0.7), ["H1 refuted in its second part", "H2 refuted", NO_HARM]),
        ((0.8, 0.8, 0.5, 0.8), (0.8, 0.8, 0.7, 0.7), ["H1 refuted: no relevant", "H2 supported", "Wrong direction", NO_HARM]),
        ((0.8, 0.5, 0.8, 0.5), (0.8, 0.8, 0.7, 0.5), ["H1 refuted in its second part", "H2", "Harm", "H4", UNCLEAR]),
        ((0.8, 0.8, 0.8, 0.8), (0.8, 0.6, 0.7, 0.5), ["H1 refuted: no", "H2", "Harm at 40 mm, in run C", "H4 undecided", OTHER]),
        ((0.8, 0.8, 0.8, 0.72), (0.8, 0.8, 0.7, 0.7), ["H1 refuted: no relevant", "The small slowing", "H2 supported", NO_HARM]),
    ],
)
def test_known_effects_get_the_reading_of_the_plan(responses, corrected, expected):
    result = analysis.analyse(made_up_policies(responses, corrected), STUDY, CHECK_2)
    assert len(result["reading"]) == len(expected)
    for line, begin in zip(result["reading"], expected):
        assert line.startswith(begin)
    assert result["response"]["at_40"]["mean"] == pytest.approx(responses[3] - responses[2], abs=0.02)


def test_large_spread_is_undecided_and_mild_sight_is_not_called_weak():
    noisy = made_up_policies((0.8, 0.8, 0.8, 0.6), (0.8, 0.8, 0.7, 0.6), spread=0.3)
    assert analysis.analyse(noisy, STUDY, CHECK_2)["reading"][0] == "H1 undecided"
    policies = made_up_policies((0.8, 0.8, 0.8, 0.5), (0.8, 0.8, 0.7, 0.5))
    mild = CHECK_2 | {"may_be_called_weak_sight": False}
    line = next(x for x in analysis.analyse(policies, STUDY, mild)["reading"] if x.startswith("H4"))
    assert "must not be called weak sight" in line


def noisy_policies(name, spread, **effects):
    """Made-up policies in which one number varies a lot between seeds."""
    policies, rng = made_up_policies(**effects), np.random.default_rng(3)
    for numbers in policies.values():
        numbers[name] += rng.normal(0, spread)
    return policies


def test_h1_always_has_a_status():
    policies = noisy_policies("response", 0.3, responses=(0.8,) * 4, corrected=(0.8, 0.8, 0.7, 0.4))
    reading = analysis.analyse(policies, STUDY, CHECK_2)["reading"]
    assert reading[0] == "H1 undecided" and reading[-1] == UNCLEAR
    effects = {"responses": (0.8, 0.3, 0.8, 0.8), "corrected": (0.8, 0.8, 0.7, 0.7)}
    policies = made_up_policies(**effects)
    for seed, shift in enumerate((-0.6, 0.6, -0.6, 0.6, 0.0)):
        policies[analysis.WRONG_SPEEDS, seed]["response"] += shift
    assert analysis.analyse(policies, STUDY, CHECK_2)["reading"][0] == "H1 undecided"
    assert analysis.analyse(policies, STUDY, CHECK_2)["reading"][1].startswith("H2 refuted")


def interval_of(mean, half):
    return {"mean": mean, "low": mean - half, "high": mean + half}


@pytest.mark.parametrize(
    "forty, more, expected",
    [
        ((-0.3, 0.1), (-0.3, 0.1), "supported"),
        ((-0.3, 0.1), (-0.14, 0.1), "undecided"),
        ((-0.3, 0.1), (-0.3, 0.4), "undecided"),
        ((0.0, 0.1), (-0.3, 0.1), "refuted"),
        ((-0.3, 0.1), (0.0, 0.1), "refuted in its second part"),
        ((-0.05, 0.03), (0.0, 0.1), "refuted"),
    ],
)
def test_the_status_of_h1_follows_the_table(forty, more, expected):
    parts = {"at_0": interval_of(0, 0.1), "at_40": interval_of(*forty), "difference": interval_of(*more)}
    assert analysis.judge_h1(parts, 0.15) == expected


def test_the_status_of_h2_follows_the_plan():
    for (mean, half), expected in {(-0.3, 0.1): "refuted", (0, 0.1): "supported", (-0.1, 0.2): "undecided"}.items():
        assert analysis.judge_h2({"at_0": interval_of(mean, half)}, 0.15) == expected


NO_EFFECT = {"responses": (0.8,) * 4, "corrected": (0.8, 0.8, 0.7, 0.7)}
VALID = {"exact_policies_work": True, "correction_can_be_followed": True, "success_can_be_read": True}


def made_up_checks(**changes):
    """Checks that agree with a main test without any effect, but for the given ones."""
    usual = {name: interval_of(0, 0.1) for name in analysis.CONTRASTS}
    names = ("response_by_analysis_of_variance", "response_far_only", "followed_mm", "C", "O")
    parts = {name: usual | changes.get(name, {}) for name in names}
    main, success = usual, {"C": usual, "O": usual}
    return main, success, {**parts, "success_log_odds": {run: parts[run] for run in "CO"}}


@pytest.mark.parametrize(
    "name, part, expected",
    [
        ("response_by_analysis_of_variance", {"at_40": interval_of(-0.1, 0.3)}, "R by analysis of variance: H1 undecided"),
        ("response_by_analysis_of_variance", {"at_0": interval_of(-0.3, 0.1)}, "R by analysis of variance: H2 refuted"),
        ("response_far_only", {"at_40": interval_of(-0.1, 0.3)}, "R without near scenes: H1 undecided"),
        ("response_far_only", {"at_0": interval_of(float("nan"), 1)}, "R without near scenes: cannot be computed"),
        ("followed_mm", {"difference": interval_of(-2, 1)}, "C - N in mm, difference: interval below 0, in R includes 0"),
        ("C", {"at_40": interval_of(2, 1)}, "Solved C in log-odds, at_40: interval above 0, in points includes 0"),
        ("O", {"at_0": interval_of(-2, 1)}, "Solved O in log-odds, at_0: interval below 0, in points includes 0"),
    ],
)
def test_a_check_with_another_reading_is_named(name, part, expected):
    limits = STUDY["analysis"]
    assert analysis.find_other_readings(*made_up_checks(), limits, VALID) == []
    found = analysis.find_other_readings(*made_up_checks(**{name: part}), limits, VALID)
    assert len(found) == 1 and found[0].startswith(expected)
    invalid = VALID | {"exact_policies_work": False}
    assert analysis.find_other_readings(*made_up_checks(**{name: part}), limits, invalid) == []
    unreadable = analysis.find_other_readings(
        *made_up_checks(**{name: part}), limits, VALID | {"success_can_be_read": False}
    )
    assert unreadable == ([] if name in "CO" else found)


def test_the_main_test_decides_against_the_checks():
    policies = made_up_policies(**NO_EFFECT)
    for seed in STUDY["conditions"]["seeds"]:
        policies[analysis.WRONG_SPEEDS, seed]["response_far_only"] -= 0.4
        policies[analysis.WRONG_SPEEDS, seed]["followed_mm"] -= 15
    result = analysis.analyse(policies, STUDY, CHECK_2)
    assert result["reading"][0].startswith("H1 refuted")
    assert "R without near scenes: H1 supported, in the main test refuted" in result["other_readings"]
    assert any(line.startswith("C - N in mm, at_40") for line in result["other_readings"])


def read(response=(0, 0, 0), corrected=(0, 0, 0), ordinary=(0, 0, 0), half=1.0, half_r=0.01, check=CHECK_2, **validity):
    """The reading for given means of the three contrasts, in the order 0 mm, 40 mm, difference."""
    response, corrected, ordinary = (
        {name: interval_of(mean, width) for name, mean in zip(analysis.CONTRASTS, means)}
        for means, width in ((response, half_r), (corrected, half), (ordinary, half))
    )
    return analysis.read_results(response, corrected, ordinary, STUDY["analysis"], VALID | validity, check)


def has(reading, begin):
    return any(line.startswith(begin) for line in reading)


def test_harm_needs_the_interval_and_the_value():
    assert has(read(corrected=(0, -12, -12)), "Harm at 40 mm, in run C")
    assert has(read(ordinary=(0, -12, -12)), "Harm at 40 mm, in run O")
    assert has(read(corrected=(0, -12, -12), ordinary=(0, -12, -12)), "Harm at 40 mm, in run C and O")
    for reading in (read(corrected=(0, -6, -6)), read(corrected=(0, -12, -12), half=13)):
        assert not has(reading, "Harm at") and has(reading, NO_HARM)
    for solved in ([131, 140, 122, 131, 129], [111, 119, 98, 108, 117]), ([120] * 5, [100] * 5):
        exact = analysis.interval((np.array(solved[1]) / 200 - np.array(solved[0]) / 200) * 100, 0.975)
        parts = {"at_0": interval_of(0, 1), "at_40": exact, "difference": exact}
        zero = {name: interval_of(0, 0.01) for name in analysis.CONTRASTS}
        found = analysis.read_results(zero, parts, parts, STUDY["analysis"], VALID, CHECK_2)
        assert has(found, "Harm at 40 mm, in run C and O")  # a loss of exactly 10 points counts


def test_h4_needs_both_of_its_conditions():
    assert has(read(corrected=(0, -12, -12)), "H4 supported")
    assert has(read(corrected=(0, -12, 0)), "H4 undecided")
    assert has(read(corrected=(-10, -32, -22)), "H4 undecided")


def test_speeds_need_a_relevant_slowing():
    assert has(read(response=(0, -0.15, -0.15)), "H1 supported")
    assert not has(read(response=(0, -0.145, -0.16), half_r=0.06), "H1 supported")
    assert has(read(response=(-0.145, 0, 0), half_r=0.06), "H2 undecided")
    assert has(read(response=(-0.15, 0, 0)), "H2 refuted")
    assert not has(read(response=(0, 0.05, 0), half_r=0.06), "Wrong direction")
    assert has(read(response=(0, 0.07, 0), half_r=0.06), "Wrong direction")


def test_mild_sight_is_always_named():
    mild = CHECK_2 | {"may_be_called_weak_sight": False}
    for means in ((0, -0.3, -0.3), (0, 0, 0)):
        assert read(response=means, check=mild)[-1].startswith("40 mm is called 'less exact sight'")
        assert not has(read(response=means), "40 mm is called")


def validity_of(ordinary=(0.9,) * 4, corrected=(0.5,) * 4, possible=(0.85,) * 4):
    table = {"solved_O": ordinary, "solved_C": corrected, "possible": possible}
    table = {name: np.repeat(np.array(values)[:, None], 5, 1) for name, values in table.items()}
    return analysis.judge_validity(table, STUDY["analysis"], STUDY["checks"]["reach"])


def test_validity_asks_for_one_group_or_for_all_as_the_plan_says():
    assert validity_of() == VALID
    assert validity_of(ordinary=(0.3, 0.6, 0.1, 0.1)) == VALID
    assert not validity_of(ordinary=(0.3, 0.59, 0.9, 0.9))["exact_policies_work"]
    assert not validity_of(possible=(0.85, 0.85, 0.85, 0.59))["correction_can_be_followed"]
    assert validity_of(corrected=(0.0, 0.0, 0.01, 0.15)) == VALID == validity_of(corrected=(0, 0, 0.99, 0.95))
    assert not validity_of(corrected=(0.5, 0.5, 0.14, 0.96))["success_can_be_read"]
    table = {"solved_O": np.zeros((4, 5)), "solved_C": np.full((4, 5), 0.5), "possible": np.full((4, 5), 0.8)}
    table["solved_O"][1] = np.array([105, 108, 126, 114, 147]) / 200  # exactly 60%
    assert analysis.judge_validity(table, STUDY["analysis"], 0.6) == VALID


def test_levels_and_signs_of_all_intervals():
    policies = made_up_policies((0.8, 0.7, 0.8, 0.5), (0.8, 0.7, 0.7, 0.4), (0.9, 0.8, 0.7, 0.5), spread=0.03)
    result = analysis.analyse(policies, STUDY, CHECK_2)
    sources = [(result["response"], "response", 1, 0.95)]
    sources += [(result["success_points"][run], f"solved_{run}", 100, 0.975) for run in "CO"]
    for contrasts, name, factor, level in sources:
        at = {c: np.array([policies[c, s][name] for s in range(5)]) * factor for c in analysis.CONDITIONS}
        zero = at[analysis.EXACT_SPEEDS] - at[analysis.EXACT]
        forty = at[analysis.WRONG_SPEEDS] - at[analysis.WRONG]
        for label, values in {"at_0": zero, "at_40": forty, "difference": forty - zero}.items():
            theirs = stats.ttest_1samp(values, 0).confidence_interval(level)
            ours = contrasts[label]
            assert (ours["mean"], ours["low"], ours["high"]) == pytest.approx((values.mean(), theirs.low, theirs.high))
    odds = result["checks"]["success_log_odds"]["C"]["at_40"]
    assert odds["mean"] == pytest.approx(np.log(0.4 / 0.6) - np.log(0.7 / 0.3), abs=0.15)


def test_numbers_that_cannot_be_computed_do_not_stop_the_analysis():
    policies = made_up_policies(**NO_EFFECT)
    policies[analysis.EXACT, 0]["response"] = float("inf")
    with np.errstate(invalid="ignore"):
        result = analysis.analyse(policies, STUDY, CHECK_2)
    assert result["reading"][0].startswith("H1") and any("cannot be" in line for line in result["other_readings"])


def test_an_invalid_stage_is_named():
    fine = analysis.analyse(made_up_policies((0.8,) * 4, (0.8, 0.8, 0.7, 0.7)), STUDY, CHECK_2)["validity"]
    assert all(fine.values())
    weak = made_up_policies((0.8,) * 4, (0.5, 0.5, 0.05, 0.05), (0.5, 0.5, 0.3, 0.3), possible=0.5)
    assert not any(analysis.analyse(weak, STUDY, CHECK_2)["validity"].values())


LARGE = {"responses": (0.8, 0.8, 0.8, 0.3), "corrected": (0.8, 0.8, 0.7, 0.3)}
VERDICTS = ("supported", "refuted", "undecided", "harm", "slow")


@pytest.mark.parametrize(
    "changes, failed",
    [
        ({"ordinary": (0.5, 0.5, 0.4, 0.4)}, ["exact policies work"]),
        ({"possible": 0.5}, ["correction can be followed"]),
        ({"ordinary": (0.5, 0.5, 0.4, 0.4), "possible": 0.5}, ["exact policies work", "correction can be followed"]),
    ],
)
def test_a_large_effect_is_not_read_if_the_stage_is_invalid(changes, failed):
    assert len(analysis.analyse(made_up_policies(**LARGE), STUDY, CHECK_2)["reading"]) == 4
    for check in (CHECK_2, CHECK_2 | {"harm_can_show": False}):
        result = analysis.analyse(made_up_policies(**LARGE, **changes), STUDY, check)
        assert result["reading"] == [f"Stage A is invalid. Not met: {'; '.join(failed)}"]
        assert not any(word in result["reading"][0].lower() for word in VERDICTS)
        assert result["response"]["at_40"]["mean"] == pytest.approx(-0.5, abs=0.02)  # the numbers stay


@pytest.mark.parametrize("corrected", [(0.8, 0.8, 0.14, 0.02), (0.99, 0.99, 0.99, 0.97)])
def test_harm_is_never_read_from_unreadable_success(corrected):
    policies = made_up_policies(LARGE["responses"], corrected, ordinary=(0.9, 0.9, 0.7, 0.3), spread=0.001)
    reading = analysis.analyse(policies, STUDY, CHECK_2)["reading"]
    assert reading[0].startswith("H1 supported") and reading[-1].startswith("Success cannot be read")
    assert not any(line.startswith(("Harm", "H4", "Speeds lower")) for line in reading)
    same = made_up_policies((0.8,) * 4, corrected, ordinary=(0.9, 0.9, 0.7, 0.3), spread=0.001)
    reading = analysis.analyse(same, STUDY, CHECK_2)["reading"]
    assert [line[:10] for line in reading] == ["H1 refuted", "H2 support", "Success ca"]
    assert analysis.analyse(same, STUDY, CHECK_2 | {"harm_can_show": False})["reading"] == reading


def test_missing_room_for_harm_is_named_unless_harm_was_found():
    no_room, note = CHECK_2 | {"harm_can_show": False}, "Check 2 left no room"
    slowed = made_up_policies(LARGE["responses"], (0.8, 0.8, 0.7, 0.7))
    assert analysis.analyse(slowed, STUDY, no_room)["reading"][-1].startswith(note)
    assert not any(line.startswith(note) for line in analysis.analyse(slowed, STUDY, CHECK_2)["reading"])
    harmed = analysis.analyse(made_up_policies(**LARGE), STUDY, no_room)["reading"]
    assert any(line.startswith("Harm") for line in harmed) and not any(line.startswith(note) for line in harmed)


def test_mcnemar_counts_scenes_that_differ():
    first, second = {1: True, 2: True, 3: False}, {1: True, 2: False, 3: False}
    assert analysis.compare_scenes(first, second) == {"only_first": 1, "only_second": 0, "p": 1.0}
    first, second = dict.fromkeys(range(20), True), {s: s >= 8 for s in range(20)}
    assert analysis.compare_scenes(first, second) == {"only_first": 8, "only_second": 0, "p": pytest.approx(2 / 2**8)}


@pytest.fixture
def stage_a(tmp_path, monkeypatch):
    """Result files of 20 made-up policies: with speeds at 40 mm, half of the correction is followed."""
    settings = copy.deepcopy(STUDY)
    monkeypatch.setattr(analysis, "results_folder", lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(analysis, "check_repository", lambda trial: None)
    monkeypatch.setattr(analysis, "write_provenance", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["analyse_stage_a.py"])
    (tmp_path / "verdict_check_2").mkdir()
    (tmp_path / "verdict_check_2" / "verdict.json").write_text(json.dumps(CHECK_2))
    for number, (condition, seed) in enumerate(product(analysis.CONDITIONS, STUDY["conditions"]["seeds"])):
        folder = tmp_path / "a" / rules.run_name(*condition, seed)
        for part in (folder, folder / "stage_a", folder / "offline"):
            part.mkdir(parents=True)
            made = {"uncommitted_changes": False, "study": settings, "git_commit": "a" * 40}
            (part / "provenance.json").write_text(json.dumps(made))
        share = 0.5 if condition == analysis.WRONG_SPEEDS else 0.8
        np.savez(folder / "stage_a" / "course.npz", **made_up_course(share, noise_m=0.002, seed=number, near=3))
        with (folder / "stage_a" / "scenes.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("run", "seed", "full", "success"))
            writer.writerows((run, s, True, s % 10 < 7) for run in "OC" for s in range(200))
            writer.writerows(("N", s, False, "") for s in range(200))
        (folder / "validation.csv").write_text(f"step,loss,training_loss\n12000,{0.03 + number / 1000},0.02\n")
        step = {"target_error_mm": 10.0 + number, "swap_followed": share}
        (folder / "offline" / "offline.json").write_text(json.dumps({"step_0": step, "step_7": step}))
    return tmp_path


def test_the_whole_analysis_finds_a_known_effect(stage_a):
    assert analysis.main() == 0
    result = json.loads((stage_a / "analysis" / "result.json").read_text(encoding="utf-8"))
    assert result["response"]["at_40"]["mean"] == pytest.approx(-0.3, abs=0.02)
    assert result["reading"][0].startswith("H1 supported") and "harm" in result["reading"][-1]
    with (stage_a / "analysis" / "policies.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 20 and {row["scenes_far"] for row in rows} == {"197"}
    report = (stage_a / "analysis" / "report.md").read_text(encoding="utf-8")
    main_table = report[: report.index("With speeds minus without:")]
    assert sum(line.startswith(("| 0 |", "| 40 |")) for line in main_table.splitlines()) == 20
    for title in analysis.CHECK_TITLES.values():
        assert sum(line.startswith(f"| {title} |") for line in report.splitlines()) == 3
    for text in ("R at step 13", "R, spread", "step 7 swap followed", "Spearman", "McNemar p", "40 mm cost 25.0 points"):
        assert text in report
    assert "No check points to another reading." in report and "at_40 in 5 of 5" in report
    assert f"All 20 runs were trained, evaluated and measured offline at commit `{'a' * 40}`." in report
    with pytest.raises(SystemExit, match="exists already"):
        analysis.main()


@pytest.mark.parametrize(
    "name", ["joint_error_zero_is_possible", "wrong_level_works", "exact_level_can_be_measured"]
)
def test_nothing_is_analysed_if_check_2_stopped_the_stage(stage_a, name):
    (stage_a / "verdict_check_2" / "verdict.json").write_text(json.dumps(CHECK_2 | {name: False}))
    with pytest.raises(SystemExit, match="check 2 stopped stage A"):
        analysis.main()


def test_near_scenes_are_those_before_the_measured_step():
    course = made_up_course(0.6, scenes=50)
    course["C/distance_m"][:5, 9] = 0.1
    course["C/distance_m"][5:20, 10] = 0.1
    assert analysis.measure_policy(course, {}, STUDY)["scenes_far"] == 45


def test_the_report_names_missing_room_for_harm(stage_a):
    verdict = CHECK_2 | {"harm_can_show": False}
    (stage_a / "verdict_check_2" / "verdict.json").write_text(json.dumps(verdict))
    assert analysis.main() == 0
    report = (stage_a / "analysis" / "report.md").read_text(encoding="utf-8")
    assert "H1 supported" in report and "- Check 2 left no room for harm to show" in report


def test_the_report_names_other_commits_and_other_readings(stage_a):
    name = rules.run_name(0.04, True, 4)
    path = stage_a / "a" / name / "stage_a" / "provenance.json"
    path.write_text(path.read_text().replace("a" * 40, "b" * 40))
    for seed in STUDY["conditions"]["seeds"]:  # slow only in scenes in which the hand comes near early
        slow, quick = (made_up_course(share, noise_m=0.002, seed=seed) for share in (0.1, 0.8))
        course = {key: np.concatenate([slow[key][:100], quick[key][100:]]) for key in slow}
        for run in "OCN":
            course[f"{run}/distance_m"][:100, 8] = 0.11
        np.savez(stage_a / "a" / rules.run_name(0.04, True, seed) / "stage_a" / "course.npz", **course)
    assert analysis.main() == 0
    report = (stage_a / "analysis" / "report.md").read_text(encoding="utf-8")
    assert "**The runs were made at different commits:**" in report
    assert f"- `{'b' * 40}`, evaluation: {name}\n" in report and f"- `{'a' * 40}`, training: all runs\n" in report
    top = report[: report.index("Validity:")]
    assert "**Checks that point to another reading.** The main test decides." in top
    assert "- H1 supported" in top and "- R without near scenes: H1 refuted, in the main test supported" in top


def test_the_report_of_an_invalid_stage_has_numbers_but_no_reading(stage_a):
    for folder in (stage_a / "a").iterdir():
        path = folder / "stage_a" / "scenes.csv"
        path.write_text(path.read_text().replace("True,True", "True,False"))
    assert analysis.main() == 0
    report = (stage_a / "analysis" / "report.md").read_text(encoding="utf-8")
    assert "- Stage A is invalid. Not met: exact policies work" in report
    assert not any(word in report.lower() for word in (*VERDICTS, "another reading"))
    assert "| R by analysis of variance | at_40 |" in report
    main_table = report[: report.index("With speeds minus without:")]
    assert sum(line.startswith(("| 0 |", "| 40 |")) for line in main_table.splitlines()) == 20


def test_the_analysis_refuses_incomplete_and_uncommitted_runs(stage_a):
    folder = stage_a / "a" / rules.run_name(0.04, True, 4)
    (folder / "provenance.json").write_text(json.dumps({"uncommitted_changes": True, "study": STUDY}))
    with pytest.raises(SystemExit, match="not committed"):
        analysis.main()
    (folder / "offline" / "offline.json").unlink()
    with pytest.raises(SystemExit, match="not complete"):
        analysis.main()
