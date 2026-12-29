from pathlib import Path

import numpy as np
import pytest
import yaml

from rivet.control import ArmLimits, IkSolver
from rivet.grasping import ArmMover, ToolChanger
from rivet.planning import PathPlanner
from rivet.sim import Robot

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("tool_suction", "tool_magnet")


def load_yaml(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


CONFIGS = {name: load_yaml(f"configs/{name}.yaml") for name in ("grasping", "ik", "motion", "planning")}


def setup():
    robot = Robot("scenes/bench.xml")
    limits = ArmLimits.from_config(CONFIGS["motion"]["arm_limits"])
    planner = PathPlanner(robot, CONFIGS["planning"])
    mover = ArmMover(robot, IkSolver(CONFIGS["ik"]), planner, limits, CONFIGS)
    return robot, ToolChanger(mover, CONFIGS["grasping"]["tools"])


def distance_to_slot(robot, tool):
    slot, slot_rotation = robot.site_pose(f"{tool}_slot")
    position, rotation = robot.object_pose(tool)
    return np.linalg.norm(position - slot), np.abs(rotation - slot_rotation).max()


def test_handle_width_matches_the_tool_data():
    handle = load_yaml("assets/tools.yaml")["handle"]
    assert CONFIGS["grasping"]["tools"]["handle_width_m"] == 2 * handle["flute_contact_radius_m"]


def test_tools_hang_still_in_the_dock():
    robot = Robot("scenes/bench.xml")
    bench = robot.model.geom("bench_top").id
    robot.step(1000)
    for tool in TOOLS:
        offset, turned = distance_to_slot(robot, tool)
        assert offset < 2e-4 and turned < 1e-3
        body = robot.model.body(tool).id
        geoms = robot.data.contact.geom[: robot.data.ncon]
        touching = geoms[(robot.model.geom_bodyid[geoms] == body).any(axis=1)]
        assert len(touching) and not (touching == bench).any()


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_is_taken_and_returned(tool):
    robot, changer = setup()
    rng = np.random.default_rng(0)
    assert changer.held_tool is None
    picked = changer.pick_up(tool, rng)
    assert picked.success, picked.reason
    assert changer.held_tool == tool
    mount, rotation = robot.site_pose("tool_mount")
    position, tool_rotation = robot.object_pose(tool)
    np.testing.assert_allclose(position, mount, atol=1e-3)
    np.testing.assert_allclose(tool_rotation, rotation, atol=0.02)
    assert distance_to_slot(robot, tool)[0] > 0.09
    with pytest.raises(ValueError, match="already holds"):
        changer.pick_up(TOOLS[0], rng)

    returned = changer.return_tool(rng)
    assert returned.success, returned.reason
    assert changer.held_tool is None
    robot.step(250)
    offset, turned = distance_to_slot(robot, tool)
    assert offset < 1e-3 and turned < 0.03
    with pytest.raises(ValueError, match="holds no tool"):
        changer.return_tool(rng)


def test_missing_tool_is_never_locked():
    robot, changer = setup()

    steps = 0

    def take_away():
        nonlocal steps
        steps += 1
        if steps == 900:
            robot.set_object_pose("tool_magnet", [-0.4, 0.3, 0.02])
        return True

    changer._mover.on_step = take_away
    result = changer.pick_up("tool_magnet", np.random.default_rng(0))
    assert not result.success and result.reason == "missed grasp"
    assert changer.held_tool is None


def test_badly_placed_handle_is_not_locked():
    robot, changer = setup()
    changer._config = {**changer._config, "max_lock_offset_m": 0.0}
    result = changer.pick_up("tool_magnet", np.random.default_rng(0))
    assert not result.success and "sit well" in result.reason
    assert changer.held_tool is None


def test_reset_opens_the_lock():
    robot = Robot("scenes/bench.xml")
    robot.set_tool_lock("tool_suction", True)
    assert robot.tool_is_locked("tool_suction")
    robot.reset("ready")
    assert not robot.tool_is_locked("tool_suction")
