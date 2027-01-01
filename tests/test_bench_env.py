"""The gymnasium environment, driven only through its actions."""

import math
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from gymnasium.utils.env_checker import check_env

from rivet.control import downward_rotation
from rivet.envs import ACTION_SIZE, CONFIG_NAMES, STATE_SIZES, BenchEnv, decode_rotation, encode_action
from rivet.grasping import HandController, grasp_pose, load_grasps
from rivet.tasks import Command, load_layout, read_poses

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = {
    name: yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8")) for name in CONFIG_NAMES
}
GRASPS = load_grasps(CONFIGS["grasping"])
LAYOUT = load_layout(CONFIGS["tasks"])
TRAVEL_HEIGHT_M = 0.24


@pytest.fixture(scope="module")
def env():
    env = BenchEnv(CONFIGS)
    yield env
    env.close()


@pytest.fixture(scope="module")
def blind_env():
    """The same environment without cameras. Rendering takes most of the time of a step."""
    env = BenchEnv({**CONFIGS, "observation": {"cameras": {}}})
    yield env
    env.close()


class Script:
    """Moves one object with hand poses at the policy rate. Knows the exact start pose."""

    def __init__(self, env):
        self.env = env
        self.hand = HandController(env.robot, CONFIGS["grasping"]["hand"])
        self.position, self.rotation = env.robot.site_pose("grasp_tcp")
        self.fingers = env.robot.hand_targets_rad
        self.last = None

    def go(self, position, rotation=None, fingers=None, time_s=1.0):
        """Move the targets evenly, with a soft start and stop. Returns True when the episode is over."""
        begin, begin_fingers = self.position, self.fingers
        begin_yaw, yaw = (math.atan2(r[1, 0], r[0, 0]) for r in (self.rotation, self.rotation))
        if rotation is not None:
            yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        yaw = begin_yaw + math.remainder(yaw - begin_yaw, 2 * math.pi)
        fingers = begin_fingers if fingers is None else fingers
        count = round(time_s * CONFIGS["environment"]["policy_rate_hz"])
        for i in range(1, count + 1):
            share = i / count
            share = share**2 * (3 - 2 * share)
            action = encode_action(
                begin + share * (np.asarray(position) - begin),
                downward_rotation(begin_yaw + share * (yaw - begin_yaw)),
                begin_fingers + share * (fingers - begin_fingers),
            )
            self.last = self.env.step(action)
            if self.last[2] or self.last[3]:
                return True
        self.position, self.rotation, self.fingers = np.asarray(position), downward_rotation(yaw), fingers
        return False

    def move(self, name, goal, goal_yaw):
        """Pick an object and put it down at a goal."""
        grasp = GRASPS[self.env.scene.kinds[name]]
        position, rotation = self.env.robot.object_pose(name)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        pick, pick_rotation = grasp_pose(grasp, position, yaw)
        place, place_rotation = grasp_pose(grasp, goal, goal_yaw)
        opened = self.hand.joint_positions(grasp.open_radius_m)
        angle = self.hand.angle_for(grasp.contact_radius_m) + grasp.squeeze_rad
        closed = np.array([angle, -angle] * 3)
        up = np.array([0.0, 0.0, TRAVEL_HEIGHT_M])
        down = [0.0, 0.0, 0.002]
        steps = [
            (pick * [1, 1, 0] + up, pick_rotation, opened, 3.0),
            (pick, pick_rotation, opened, 1.5),
            (pick, pick_rotation, closed, 1.0),
            (pick * [1, 1, 0] + up, pick_rotation, closed, 2.0),
            (place * [1, 1, 0] + up, place_rotation, closed, 4.0),
            (place + down, place_rotation, closed, 2.0),
            (place + down, place_rotation, opened, 1.0),
            (place * [1, 1, 0] + up, place_rotation, opened, 1.5),
        ]
        return any(self.go(*step) for step in steps)


def test_passes_the_gymnasium_checker(env):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # advice on value ranges; errors are still raised
        check_env(env, skip_render_check=True, skip_close_check=True)


def test_observation_has_images_and_state_but_no_object_poses(env):
    observation, info = env.reset(seed=0)
    assert set(observation) == set(CONFIGS["observation"]["cameras"]) | set(STATE_SIZES)
    assert env.observation_space.contains(observation)
    assert set(info) == {"command", "success", "failure", "collisions", "unreachable", "speed_ratio"}
    assert set(info["command"]) == {"task", "kind", "place"}


def test_same_seed_and_actions_give_the_same_episode(env):
    def episode(seed):
        observation, info = env.reset(seed=seed)
        script = Script(env)
        script.go([0.2, 0.4, 0.2], downward_rotation(0.8))
        return observation, script.last[0], info["command"]

    first, second, other = episode(5), episode(5), episode(6)
    for one, two in zip(first[:2], second[:2]):
        for name in one:
            np.testing.assert_array_equal(one[name], two[name], err_msg=name)
    assert first[2] == second[2]
    assert not np.array_equal(first[0]["overhead_cam"], other[0]["overhead_cam"])


def test_watching_the_physics_steps_changes_nothing(blind_env):
    ends, times = [], []
    for watch in (None, lambda: times.append(blind_env.robot.data.time)):
        blind_env.reset(seed=3, options={"task": "fetch"})
        blind_env.on_step = watch
        try:
            blind_env.step(blind_env.action_space.low)
        finally:
            blind_env.on_step = None
        ends.append(blind_env.robot.data.qpos.copy())
    assert np.array_equal(*ends)
    assert np.allclose(np.diff(times), blind_env.robot.model.opt.timestep)
    assert len(times) == round(blind_env.period_s / blind_env.robot.model.opt.timestep)


@pytest.mark.parametrize("task, seed", [("fetch", 1), ("fetch", 2), ("sort", 1)])
def test_a_task_is_completed_through_actions_alone(blind_env, task, seed):
    blind_env.reset(seed=seed, options={"task": task})
    command, kinds = blind_env.scene.command, blind_env.scene.kinds
    script = Script(blind_env)
    slots = LAYOUT.slots(command.kind, command.place)
    named = [name for name, kind in kinds.items() if kind == command.kind]
    for i, name in enumerate(named):
        assert script.last is None or script.last[1] == 0.0  # not done before the last object
        over = script.move(name, *slots[i])
    _, reward, terminated, truncated, info = script.last
    assert over and terminated and not truncated, info
    assert reward == 1.0 and info["success"], info
    assert not info["collisions"] and info["unreachable"] == 0
    assert info["speed_ratio"] < 1.0


def test_a_given_scene_is_used_with_another_command(blind_env):
    blind_env.reset(seed=3, options={"task": "fetch"})
    first = blind_env.scene
    other = next(kind for kind in first.kinds.values() if kind != first.command.kind)
    scene = replace(first, command=Command("fetch", other, "hand_over_zone"))
    _, info = blind_env.reset(seed=4, options={"scene": scene})
    assert info["command"]["kind"] == other
    assert blind_env.scene.starts is first.starts and set(blind_env.robot.objects) == set(first.kinds)
    absent = next(kind for kind in blind_env.items if kind not in first.kinds.values())
    with pytest.raises(ValueError, match="cannot fetch"):
        blind_env.reset(options={"scene": replace(first, command=Command("fetch", absent, "hand_over_zone"))})


def test_the_policy_gets_what_was_read_and_the_scene_keeps_the_right_command(blind_env):
    class Listener:
        uses_exact_poses = False

        def start(self, *command):
            self.command = command

        def act(self, observation, object_pose):
            raise StopIteration

    run_scene = pytest.importorskip("rivet.policy.evaluation", exc_type=ImportError).run_scene
    policy, right = Listener(), Command("sort", "nut", "left_bin")
    with pytest.raises(StopIteration):
        run_scene(blind_env, policy, 3, "sort", command=right, told=Command("sort", "nut", "right_bin"))
    assert policy.command == ("sort", "nut", "right_bin") and blind_env.scene.command == right
    with pytest.raises(StopIteration):
        run_scene(blind_env, policy, 3, "sort", command=right)
    assert policy.command == ("sort", "nut", "left_bin")


def test_a_scene_goes_on_with_the_next_command(blind_env):
    blind_env.reset(seed=3, options={"task": "fetch"})
    robot, kinds = blind_env.robot, dict(blind_env.scene.kinds)
    ready, start = robot.arm_positions_rad, read_poses(robot)
    action = encode_action([0.1, 0.4, 0.3], downward_rotation(0.0), robot.hand_targets_rad)
    for _ in range(15):
        blind_env.step(action)
    assert np.abs(robot.arm_positions_rad - ready).max() > 0.1
    blind_env.return_to_ready()
    np.testing.assert_allclose(robot.arm_positions_rad, ready, atol=0.01)
    away, *others = kinds
    _, info = blind_env.resume(Command("tidy"), {name: kinds[name] for name in others})
    assert blind_env.robot is robot and info["command"]["task"] == "tidy"
    for name, (position, _) in read_poses(robot).items():
        np.testing.assert_allclose(position, start[name][0], atol=1e-3)
    # An object that the command does not deal with must stay as well.
    robot.set_object_pose(away, start[away][0] + [0.0, 0.02, 0.0])
    *_, terminated, _, info = blind_env.step(action)
    assert terminated and info["failure"] == f"{away} was moved, but not named"


def hold_still(blind_env):
    position, rotation = blind_env.robot.site_pose("grasp_tcp")
    return encode_action(position, rotation, blind_env.robot.hand_targets_rad)


def test_moving_an_object_that_was_not_named_ends_the_episode(blind_env):
    blind_env.reset(seed=1, options={"task": "fetch"})
    other = next(n for n, kind in blind_env.scene.kinds.items() if kind != blind_env.scene.command.kind)
    action = hold_still(blind_env)
    blind_env.robot.set_object_pose(other, blind_env.robot.object_pose(other)[0] + [0.02, 0.0, 0.0])
    _, reward, terminated, _, info = blind_env.step(action)
    assert terminated and reward == 0.0 and other in info["failure"]


def test_a_rocking_object_is_not_judged_before_it_rests(blind_env):
    blind_env.reset(seed=1, options={"task": "fetch"})
    action = hold_still(blind_env)
    joint = blind_env.robot.data.joint(f"{blind_env.robot.objects[0]}_free")
    joint.qvel[3:] = [1.0, 0.0, 0.0]
    assert not blind_env._objects_at_rest()
    tilt = math.radians(8) / 2
    joint.qpos[3:] = [math.cos(tilt), math.sin(tilt), 0.0, 0.0]
    joint.qpos[2] += 0.02
    joint.qvel[:] = 0.0  # still for an instant, but about to fall back on its base
    assert blind_env._objects_at_rest()
    _, _, terminated, _, info = blind_env.step(action)
    assert not terminated and info["failure"] == ""


def test_an_object_that_falls_off_the_bench_ends_the_episode(blind_env):
    blind_env.reset(seed=1, options={"task": "fetch"})
    action = hold_still(blind_env)
    blind_env.robot.set_object_pose(blind_env.robot.objects[0], [0.0, 0.9, 0.0])
    for _ in range(10):
        _, reward, terminated, _, info = blind_env.step(action)
        if terminated:
            break
    assert terminated and reward == 0.0 and "fell off" in info["failure"]


def test_hitting_the_bench_is_a_collision_and_rules_out_success(blind_env):
    blind_env.reset(seed=1, options={"task": "fetch"})
    script = Script(blind_env)
    script.go([0.0, 0.52, 0.005], time_s=2.0)
    assert any("bench_top" in pair for pair in script.last[4]["collisions"])
    name = next(n for n, kind in blind_env.scene.kinds.items() if kind == blind_env.scene.command.kind)
    script.go([0.0, 0.45, 0.3], time_s=2.0)
    blind_env.robot.set_object_pose(name, *LAYOUT.slots(blind_env.scene.command.kind, "hand_over_zone")[0])
    action = hold_still(blind_env)
    for _ in range(5):  # judged once everything has been at rest for a whole period
        _, reward, terminated, _, info = blind_env.step(action)
        if terminated:
            break
    assert terminated and reward == 0.0 and not info["success"] and info["failure"] == ""


def test_time_limit_truncates(blind_env):
    limit = dict(CONFIGS["tasks"], run=dict(CONFIGS["tasks"]["run"], time_limit_s=0.5))
    short = BenchEnv({**CONFIGS, "tasks": limit}, task="fetch")
    try:
        short.reset(seed=0)
        action = hold_still(short)
        ends = [short.step(action)[2:4] for _ in range(5)]
        assert ends == [(False, False)] * 4 + [(False, True)]
    finally:
        short.close()


def test_a_pose_out_of_reach_is_counted_and_the_arm_can_come_back(blind_env):
    blind_env.reset(seed=0)
    start = hold_still(blind_env)
    far = start.copy()
    far[:3] = [0.65, 0.7, 0.7]
    for _ in range(3):
        info = blind_env.step(far)[4]
    assert info["unreachable"] == 3
    for _ in range(40):
        info = blind_env.step(start)[4]
    assert info["unreachable"] == 3
    np.testing.assert_allclose(blind_env.robot.site_pose("grasp_tcp")[0], start[:3], atol=0.002)


def test_wild_actions_never_break_the_speed_limit(blind_env):
    blind_env.reset(seed=3)
    blind_env.action_space.seed(0)
    for _ in range(40):
        info = blind_env.step(blind_env.action_space.sample())[4]
    assert info["speed_ratio"] <= 1.0


def test_actions_of_the_wrong_shape_or_not_finite_are_refused(blind_env):
    blind_env.reset(seed=0)
    with pytest.raises(ValueError):
        blind_env.step(np.zeros(ACTION_SIZE - 1))
    with pytest.raises(ValueError):
        blind_env.step(np.full(ACTION_SIZE, np.nan))
    with pytest.raises(ValueError, match="unknown task"):
        blind_env.reset(options={"task": "juggle"})


def test_rotation_survives_noise_and_encoding():
    rotation = downward_rotation(0.7)
    action = encode_action([0, 0, 0], rotation, np.zeros(6))
    np.testing.assert_allclose(decode_rotation(action), rotation, atol=1e-6)
    noisy = decode_rotation(action + np.random.default_rng(0).normal(0, 0.05, ACTION_SIZE))
    np.testing.assert_allclose(noisy.T @ noisy, np.eye(3), atol=1e-9)
    assert np.linalg.det(noisy) == pytest.approx(1.0)
    assert decode_rotation(np.zeros(ACTION_SIZE)) is None
