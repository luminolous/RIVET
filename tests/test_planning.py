from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from rivet.planning import CollisionChecker, PathPlanner
from rivet.sim import ARM_JOINTS, Robot

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "planning.yaml"
YAW = ARM_JOINTS.index("shoulder_yaw")


@pytest.fixture(scope="module")
def config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def robot():
    return Robot("scenes/bench_obstacle.xml")


@pytest.fixture(scope="module")
def planner(robot, config):
    return PathPlanner(robot, config)


@pytest.fixture(scope="module")
def ready():
    return Robot("rivet.xml").arm_positions_rad


def turned(arm, yaw_rad):
    arm = arm.copy()
    arm[YAW] = yaw_rad
    return arm


def assert_path_is_free(robot, config, path):
    """Check the path on a grid of its own, with half the clearance."""
    checker = CollisionChecker(
        robot, config["clearance_m"] / 2, config["joint_reach_m"], config["max_motion_per_check_m"]
    )
    poses, _, _ = path.sample(np.linspace(0.0, path.length, 2000))
    assert all(checker.is_free(pose) for pose in poses)


def test_checker_sees_the_obstacle_and_the_bench(planner, ready):
    checker = planner.checker
    assert not checker.is_free(ready)  # the hand is inside the box
    assert checker.is_free(turned(ready, 0.9))
    into_the_bench = turned(ready, 0.9)
    into_the_bench[ARM_JOINTS.index("shoulder_pitch")] += 0.6
    assert not checker.is_free(into_the_bench)


def test_checker_sees_self_collision(config):
    # Without a bench, only the robot itself is left to touch.
    robot = Robot("rivet.xml")
    checker = CollisionChecker(
        robot, config["clearance_m"], config["joint_reach_m"], config["max_motion_per_check_m"]
    )
    folded = np.zeros(7)  # the arm bends over until finger_a touches the base
    folded[ARM_JOINTS.index("shoulder_pitch")] = np.radians(60)
    folded[ARM_JOINTS.index("elbow_pitch")] = np.radians(130)
    folded[ARM_JOINTS.index("wrist_pitch")] = np.radians(60)
    assert checker.is_free(np.zeros(7))
    assert not checker.is_free(folded)


def test_checker_keeps_the_clearance(robot, config, ready):
    def checker(clearance_m):
        return CollisionChecker(
            robot, clearance_m, config["joint_reach_m"], config["max_motion_per_check_m"]
        )

    # Turn toward the box until it is closer than 40 mm, and compare with the measured gap.
    wide = checker(0.04)
    yaw = next(y for y in np.arange(0.9, 0.0, -0.01) if not wide.is_free(turned(ready, y)))
    pose = turned(ready, yaw)
    gap = wide.nearest_distance_m(pose)
    assert 0 < gap < 0.04
    assert not checker(gap + 0.001).is_free(pose)
    assert checker(gap - 0.001).is_free(pose)


def test_checker_ignores_contacts_between_objects(config):
    # The tools stand on the bench and touch it, but the robot is free.
    robot = Robot("scenes/bench.xml")
    robot.step(100)
    assert robot.data.ncon > 0
    checker = CollisionChecker(
        robot, config["clearance_m"], config["joint_reach_m"], config["max_motion_per_check_m"]
    )
    assert checker.is_free(robot.arm_positions_rad)


def test_checker_leaves_the_simulation_alone(planner, robot, ready):
    before = robot.data.qpos.copy()
    margins = robot.model.geom_margin.copy()
    planner.checker.is_free(turned(ready, 1.0))
    np.testing.assert_array_equal(robot.data.qpos, before)
    np.testing.assert_array_equal(robot.model.geom_margin, margins)


def test_joint_reach_bounds_the_motion_of_the_robot(config):
    # `max_motion_per_check_m` only holds if no geom moves faster than `joint_reach_m` says.
    robot = Robot("rivet.xml")
    rng = np.random.default_rng(0)
    model, data = robot.model, robot.data
    lower, upper = robot.arm_limits_rad.T
    for _ in range(300):
        arm = rng.uniform(lower, upper)
        for name, value in zip(ARM_JOINTS, arm):
            data.joint(name).qpos = value
        mujoco.mj_forward(model, data)
        for name in ARM_JOINTS:
            joint = model.joint(name).id
            first_body = model.jnt_bodyid[joint]
            for geom in np.flatnonzero(model.geom_contype):
                if model.geom_bodyid[geom] < first_body:
                    continue
                offset = data.geom_xpos[geom] - data.xanchor[joint]
                from_axis = np.linalg.norm(np.cross(offset, data.xaxis[joint]))
                assert from_axis + model.geom_rbound[geom] <= config["joint_reach_m"][name]


def test_free_move_is_direct(planner, ready):
    plan = planner.plan(turned(ready, 0.8), turned(ready, 1.5), np.random.default_rng(0))
    assert plan.direct
    assert len(plan.path.waypoints_rad) == 2


@pytest.mark.parametrize("seed", range(5))
def test_blocked_move_goes_around(planner, robot, config, ready, seed):
    start, goal = turned(ready, 0.9), turned(ready, -0.9)
    plan = planner.plan(start, goal, np.random.default_rng(seed))
    assert not plan.direct
    np.testing.assert_array_equal(plan.path.waypoints_rad[[0, -1]], [start, goal])
    lower, upper = robot.arm_limits_rad.T
    assert ((plan.path.waypoints_rad >= lower) & (plan.path.waypoints_rad <= upper)).all()
    assert_path_is_free(robot, config, plan.path)


def test_same_seed_gives_the_same_path(planner, ready):
    start, goal = turned(ready, 0.9), turned(ready, -0.9)
    first, second = (planner.plan(start, goal, np.random.default_rng(7)) for _ in range(2))
    np.testing.assert_array_equal(first.path.waypoints_rad, second.path.waypoints_rad)


def test_blocked_goal_gives_no_plan(planner, ready):
    assert planner.plan(turned(ready, 0.9), ready, np.random.default_rng(0)) is None


def test_path_with_a_bad_corner_is_replaced(robot, config, ready, monkeypatch):
    planner = PathPlanner(robot, config)
    round_corners = planner._round_corners
    calls = []

    def fail_once(points):
        calls.append(points)
        return None if len(calls) == 1 else round_corners(points)

    monkeypatch.setattr(planner, "_round_corners", fail_once)
    plan = planner.plan(turned(ready, 0.9), turned(ready, -0.9), np.random.default_rng(0))
    assert len(calls) >= 2
    assert_path_is_free(robot, config, plan.path)


def test_search_gives_up_at_the_limit(robot, config, ready):
    planner = PathPlanner(robot, {**config, "max_iterations": 1})
    assert planner.plan(turned(ready, 0.9), turned(ready, -0.9), np.random.default_rng(0)) is None


def test_poses_outside_the_limits_are_rejected(planner, ready):
    with pytest.raises(ValueError):
        planner.plan(turned(ready, 0.9), turned(ready, 4.0), np.random.default_rng(0))


@pytest.fixture
def carrying(config):
    """An arm with the long screwdriver between its fingers, well above an empty bench."""
    robot = Robot("scenes/bench_empty.xml", ["screwdriver", "enclosure"])
    hand, _ = robot.site_pose("grasp_tcp")
    robot.set_object_pose("screwdriver", hand)
    checker = CollisionChecker(
        robot, config["clearance_m"], config["joint_reach_m"], config["max_motion_per_check_m"]
    )
    return robot, checker


def test_held_object_may_touch_the_hand_only_while_held(carrying, ready):
    _, checker = carrying
    assert not checker.is_free(ready)
    checker.hold("screwdriver")
    assert checker.is_free(ready)
    checker.hold()
    assert not checker.is_free(ready)


def test_held_object_moves_with_the_hand(carrying, ready):
    robot, checker = carrying
    checker.hold("screwdriver")
    goal = turned(ready, 0.8)
    goal[ARM_JOINTS.index("wrist_roll")] += 0.5
    assert checker.is_free(goal)
    held = checker._data.joint("screwdriver_free").qpos[:3] - checker._data.site("grasp_tcp").xpos
    before = robot.object_pose("screwdriver")[0] - robot.site_pose("grasp_tcp")[0]
    # The same offset in the hand frame, so its length stays while its direction turns.
    assert np.linalg.norm(held) == pytest.approx(np.linalg.norm(before), abs=1e-9)
    np.testing.assert_allclose(
        checker._data.site("grasp_tcp").xmat.reshape(3, 3).T @ held,
        robot.site_pose("grasp_tcp")[1].T @ before,
        atol=1e-9,
    )


def test_held_object_is_checked_against_other_objects(carrying, ready):
    robot, checker = carrying
    # The box is under the screwdriver's handle end, clear of the fingers.
    hand, _ = robot.site_pose("grasp_tcp")
    robot.set_object_pose("enclosure", hand + [0.15, 0.0, -0.02])
    robot.set_object_pose("screwdriver", hand + [0.02, 0.0, 0.0])
    checker.update_scene(robot)
    checker.hold("screwdriver")
    assert not checker.is_free(ready)
    robot.set_object_pose("enclosure", hand + [0.3, 0.0, -0.02])
    checker.update_scene(robot)
    checker.hold("screwdriver")
    assert checker.is_free(ready)


def test_tool_and_object_may_touch_each_other_while_both_are_held(carrying, ready):
    robot, checker = carrying
    hand, _ = robot.site_pose("grasp_tcp")
    robot.set_object_pose("enclosure", hand + [0.0, 0.0, -0.04])  # its top touches the screwdriver
    checker.update_scene(robot)
    checker.hold("screwdriver")
    assert not checker.is_free(ready)
    checker.hold("screwdriver", "enclosure")
    assert checker.is_free(ready)
