import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from rivet.control import ArmLimits, IkSolver
from rivet.grasping import ArmMover, PickPlace, Stopped, load_grasps
from rivet.planning import PathPlanner
from rivet.sim import Robot

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
START_M, GOAL_M = [-0.3, 0.3, 0.0], np.array([0.25, 0.4, 0.0])
GOAL_YAW = 1.0


def load_config(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def configs():
    return {name: load_config(name) for name in ("grasping", "ik", "motion", "planning")}


@pytest.fixture(scope="module")
def grasps(configs):
    return load_grasps(configs["grasping"])


def setup(configs, name, on_step=lambda: True):
    robot = Robot("scenes/bench_empty.xml", [name])
    robot.set_object_pose(name, START_M, 0.4)
    limits = ArmLimits.from_config(configs["motion"]["arm_limits"])
    planner = PathPlanner(robot, configs["planning"])
    mover = ArmMover(robot, IkSolver(configs["ik"]), planner, limits, configs, on_step)
    return robot, PickPlace(mover, configs["grasping"]["pick_place"])


@pytest.mark.parametrize("name", ["glass_vial", "screwdriver"])
def test_object_ends_at_the_goal(configs, grasps, name):
    robot, pick_place = setup(configs, name)
    result = pick_place.run(name, grasps[name], GOAL_M, GOAL_YAW, np.random.default_rng(0))
    assert result.success, result.reason
    robot.step(250)
    position, rotation = robot.object_pose(name)
    np.testing.assert_allclose(position, GOAL_M, atol=0.005)
    assert math.atan2(rotation[1, 0], rotation[0, 0]) == pytest.approx(GOAL_YAW, abs=0.1)
    assert not robot.finger_touch_n.any()


def test_goal_out_of_reach_fails_before_the_arm_moves(configs, grasps):
    robot, pick_place = setup(configs, "glass_vial")
    ready = robot.arm_positions_rad
    result = pick_place.run("glass_vial", grasps["glass_vial"], [0.75, 0.6, 0.0], 0.0, np.random.default_rng(0))
    assert not result.success and result.reason == "goal out of reach or blocked"
    np.testing.assert_allclose(robot.arm_positions_rad, ready, atol=1e-3)


def test_object_that_disappears_is_a_missed_grasp(configs, grasps):
    steps = 0

    def remove_later():
        nonlocal steps
        steps += 1
        if steps == 500:
            robot.set_object_pose("glass_vial", [0.6, 0.5, 0.0])
        return True

    robot, pick_place = setup(configs, "glass_vial", remove_later)
    result = pick_place.run("glass_vial", grasps["glass_vial"], GOAL_M, 0.0, np.random.default_rng(0))
    assert not result.success and result.reason == "missed grasp"


def test_caller_can_stop_the_run(configs, grasps):
    _, pick_place = setup(configs, "glass_vial", lambda: False)
    with pytest.raises(Stopped):
        pick_place.run("glass_vial", grasps["glass_vial"], GOAL_M, 0.0, np.random.default_rng(0))
