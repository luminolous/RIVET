import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from rivet.control import ArmLimits, IkSolver
from rivet.grasping import ArmMover, ToolChanger, ToolPlace, load_attachments, load_grasps, why_not_attached
from rivet.planning import PathPlanner
from rivet.sim import Robot, load_objects

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = {
    name: yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    for name in ("grasping", "ik", "motion", "objects", "planning")
}
OBJECTS = load_objects(CONFIGS["objects"])
ATTACHMENTS = load_attachments(CONFIGS["grasping"])
RULES = CONFIGS["grasping"]["attach"]
SPOT_M = np.array([0.0, 0.4, 0.0])


def touch(name, tool, point_m, offset_m=(0.0, 0.0), tilt_rad=0.0):
    """A tool pressed lightly on an object, without the arm. Returns the robot and the verdict."""
    robot = Robot("scenes/bench.xml", [name])
    robot.set_object_pose(name, SPOT_M)
    length = np.linalg.norm(robot.site_pose(f"{tool}_tcp")[0] - robot.site_pose(f"{tool}_origin")[0])
    joint = robot.data.joint(f"{tool}_free")
    # Half a turn about x points the tool down; the extra angle tilts it about its tip.
    half = (math.pi + tilt_rad) / 2
    down = np.array([0.0, math.sin(tilt_rad), -math.cos(tilt_rad)])
    tip = SPOT_M + point_m + [*offset_m, -RULES["press_m"]]
    joint.qpos[:3] = tip - length * down
    joint.qpos[3:] = [math.cos(half), math.sin(half), 0.0, 0.0]
    robot.step()
    return robot, why_not_attached(robot, tool, OBJECTS[name], RULES)


def test_every_training_object_has_one_way_to_be_held():
    fingers = set(load_grasps(CONFIGS["grasping"]))
    assert not fingers & set(ATTACHMENTS)
    assert fingers | set(ATTACHMENTS) == {n for n, o in OBJECTS.items() if not o.held_back}
    for name, attachment in ATTACHMENTS.items():
        assert attachment.tool == f"tool_{OBJECTS[name].grasp}"


@pytest.mark.parametrize("name", ATTACHMENTS)
def test_tool_holds_each_object_at_its_point(name):
    robot, reason = touch(name, ATTACHMENTS[name].tool, ATTACHMENTS[name].point_m)
    assert reason is None
    tool = ATTACHMENTS[name].tool
    before = robot.object_pose(name)[0] - robot.object_pose(tool)[0]
    robot.attach_object(tool, name)
    assert robot.object_is_attached(tool, name)
    for body in (tool, name):  # throw both upwards
        robot.data.joint(f"{body}_free").qvel[2] = 1.0
    robot.step(50)
    after = robot.object_pose(name)[0] - robot.object_pose(tool)[0]
    assert robot.object_pose(name)[0][2] > 0.02
    assert np.linalg.norm(after) == pytest.approx(np.linalg.norm(before), abs=5e-4)
    robot.detach_object(tool, name)
    assert not robot.object_is_attached(tool, name)


def test_suction_needs_its_whole_rim_on_a_flat_surface():
    point = ATTACHMENTS["enclosure"].point_m
    assert touch("enclosure", "tool_suction", point, (0.045, 0.0))[1] is None
    assert touch("enclosure", "tool_suction", point, (0.055, 0.0))[1] == "cup rim is not covered"
    assert touch("enclosure", "tool_suction", point, tilt_rad=math.radians(8))[1] is not None
    # A chip on the circuit board is in the way of the rim.
    assert touch("pcb", "tool_suction", ATTACHMENTS["pcb"].point_m, (0.02, 0.0))[1] == "cup is tilted"
    assert touch("enclosure", "tool_suction", point + [0.0, 0.0, 0.01])[1] == "cup does not touch"


def test_magnet_needs_steel_and_contact():
    point = ATTACHMENTS["enclosure"].point_m
    assert touch("enclosure", "tool_magnet", point)[1] == "object is not steel"
    nut = ATTACHMENTS["nut"].point_m
    assert touch("nut", "tool_magnet", nut + [0.0, 0.0, 0.005])[1] == "magnet does not touch"


@pytest.mark.parametrize("name", ["pcb", "nut"])
def test_object_is_placed_with_a_tool(name):
    robot = Robot("scenes/bench.xml", [name])
    robot.set_object_pose(name, [-0.3, 0.3, 0.0], 0.4)
    goal = np.array([0.1, 0.45, 0.0])
    limits = ArmLimits.from_config(CONFIGS["motion"]["arm_limits"])
    planner = PathPlanner(robot, CONFIGS["planning"])
    mover = ArmMover(robot, IkSolver(CONFIGS["ik"]), planner, limits, CONFIGS)
    changer = ToolChanger(mover, CONFIGS["grasping"]["tools"])
    tool_place = ToolPlace(mover, CONFIGS["grasping"])
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="does not hold"):
        tool_place.run(OBJECTS[name], ATTACHMENTS[name], goal, 1.0, rng)

    assert changer.pick_up(ATTACHMENTS[name].tool, rng).success
    result = tool_place.run(OBJECTS[name], ATTACHMENTS[name], goal, 1.0, rng)
    assert result.success, result.reason
    assert changer.return_tool(rng).success
    position, rotation = robot.object_pose(name)
    np.testing.assert_allclose(position, goal, atol=0.003)
    assert math.atan2(rotation[1, 0], rotation[0, 0]) == pytest.approx(1.0, abs=0.05)
