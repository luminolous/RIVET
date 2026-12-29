import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from rivet.control import IkSolver
from rivet.grasping import HandController, HandState, ObjectHold, grasp_pose, load_grasps
from rivet.grasping.grasps import PAD_ROUNDING_M
from rivet.sim import ARM_JOINTS, HAND_JOINTS, Robot, load_objects

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCENE = "scenes/bench_empty.xml"
SPOT_M = np.array([0.0, 0.42, 0.0])


def load_config(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


CONFIG = load_config("grasping.yaml")
GRASPS = load_grasps(CONFIG)
OBJECTS = load_objects(load_config("objects.yaml"))


@pytest.fixture(scope="module")
def solver():
    return IkSolver(load_config("ik.yaml"))


@pytest.fixture(scope="module")
def vial_robot():
    return Robot(SCENE, ["glass_vial"])


def ready_to_grasp(robot, solver, name, grasp):
    """Put the open hand around an object without simulating the approach."""
    robot.reset("ready")
    robot.set_object_pose(name, SPOT_M)
    position, rotation = grasp_pose(grasp, SPOT_M, 0.0)
    arm = solver.solve_goal(position, rotation, robot.arm_positions_rad).arm_positions_rad
    hand = HandController(robot, CONFIG["hand"])
    joints = hand.joint_positions(grasp.open_radius_m)
    for joint, value in zip(ARM_JOINTS + HAND_JOINTS, np.concatenate([arm, joints])):
        robot.data.joint(joint).qpos = value
    robot.set_arm_targets(arm)
    robot.set_hand_targets(joints)
    mujoco.mj_forward(robot.model, robot.data)
    return HandController(robot, CONFIG["hand"])


def run(robot, hand, time_s):
    """Run the fingers for a while. Returns every state seen, in order."""
    states = [hand.state]
    for _ in range(round(time_s / robot.model.opt.timestep)):
        state = hand.update()
        robot.step()
        if state is not states[-1]:
            states.append(state)
    return states


def test_every_object_has_a_grasp_that_matches_its_config():
    assert set(GRASPS) == set(OBJECTS)
    assert all(CONFIG["grasps"][name]["preset"] == OBJECTS[name].grasp for name in GRASPS)


@pytest.mark.parametrize("name", GRASPS)
def test_open_hand_fits_the_finger_range(vial_robot, name):
    hand = HandController(vial_robot, CONFIG["hand"])
    assert GRASPS[name].open_radius_m <= hand.max_radius_m
    assert GRASPS[name].contact_radius_m > CONFIG["hand"]["closed_radius_m"]


@pytest.mark.parametrize("name", [n for n, o in OBJECTS.items() if o.held_back])
def test_held_back_grasps_follow_from_the_object_size(name):
    # Only calculated. Held-back objects are never grasped in tests.
    assert GRASPS[name].width_m == pytest.approx(OBJECTS[name].size_m[1])
    np.testing.assert_array_equal(GRASPS[name].point_m[:2], 0.0)


def test_pad_radius_matches_the_model(vial_robot):
    hand = HandController(vial_robot, CONFIG["hand"])
    # From the finger geometry: 22.5 mm - 48 mm * sin(12.64 deg) = 12 mm.
    assert hand.angle_for(0.012) == pytest.approx(math.radians(12.64), abs=1e-3)
    assert hand.max_radius_m == pytest.approx(0.0465, abs=1e-4)
    with pytest.raises(ValueError, match="outside"):
        hand.angle_for(0.05)
    for finger in "abc":
        assert vial_robot.model.geom(f"finger_{finger}_pad").size[0] == PAD_ROUNDING_M


@pytest.mark.parametrize("turn", [0.0, math.pi])
def test_side_grasp_is_centred_on_the_object(vial_robot, solver, turn):
    """At the contact radius, the pads touch planes at half the width on both sides."""
    grasp = GRASPS["screwdriver"]
    position, rotation = grasp_pose(grasp, SPOT_M, 0.0, turn)
    joints = HandController(vial_robot, CONFIG["hand"]).joint_positions(grasp.contact_radius_m)
    vial_robot.reset("ready")
    arm = solver.solve_goal(position, rotation, vial_robot.arm_positions_rad).arm_positions_rad
    for joint, value in zip(ARM_JOINTS + HAND_JOINTS, np.concatenate([arm, joints])):
        vial_robot.data.joint(joint).qpos = value
    mujoco.mj_forward(vial_robot.model, vial_robot.data)
    side = -1.0 if turn == 0.0 else 1.0
    y = [vial_robot.data.geom(f"finger_{f}_pad").xpos[1] - SPOT_M[1] for f in "abc"]
    np.testing.assert_allclose(
        [side * y[0] - PAD_ROUNDING_M, -side * y[1] - PAD_ROUNDING_M, -side * y[2] - PAD_ROUNDING_M],
        grasp.width_m / 2,
        atol=5e-4,
    )
    with pytest.raises(ValueError, match="turn"):
        grasp_pose(grasp, SPOT_M, 0.0, 0.5)


def test_grasp_point_turns_with_the_object():
    grasp = GRASPS["cable"]
    position, _ = grasp_pose(grasp, SPOT_M, 1.0, 0.3)
    np.testing.assert_allclose(position, SPOT_M + grasp.point_m)
    screwdriver = GRASPS["screwdriver"]
    ahead, _ = grasp_pose(screwdriver, SPOT_M, 0.0)
    turned, _ = grasp_pose(screwdriver, SPOT_M, math.pi / 2)
    x, y, _ = ahead - SPOT_M
    np.testing.assert_allclose((turned - SPOT_M)[:2], [-y, x], atol=1e-12)


def test_hand_closes_holds_and_opens_again(vial_robot, solver):
    grasp = GRASPS["glass_vial"]
    hand = ready_to_grasp(vial_robot, solver, "glass_vial", grasp)
    assert vial_robot.finger_touch_n.max() == 0.0
    hand.close(grasp.squeeze_rad)
    assert run(vial_robot, hand, 2.0) == [HandState.CLOSING, HandState.SQUEEZING, HandState.HOLDING]
    assert vial_robot.finger_touch_n.min() > 1.0
    hand.open(grasp.open_radius_m)
    assert run(vial_robot, hand, 1.0) == [HandState.OPENING, HandState.OPEN]
    position, rotation = vial_robot.object_pose("glass_vial")
    np.testing.assert_allclose(position, SPOT_M, atol=0.002)
    assert rotation[2, 2] > 0.999


def test_closing_without_an_object_is_a_miss(vial_robot, solver):
    hand = ready_to_grasp(vial_robot, solver, "glass_vial", GRASPS["glass_vial"])
    vial_robot.set_object_pose("glass_vial", [0.5, 0.2, 0.0])
    hand.close(0.1)
    assert run(vial_robot, hand, 3.0) == [HandState.CLOSING, HandState.MISSED]


def test_losing_the_object_is_noticed(vial_robot, solver):
    grasp = GRASPS["glass_vial"]
    hand = ready_to_grasp(vial_robot, solver, "glass_vial", grasp)
    hand.close(grasp.squeeze_rad)
    run(vial_robot, hand, 2.0)
    vial_robot.set_object_pose("glass_vial", [0.5, 0.2, 0.0])
    # The pads jump inwards; the squeeze stops before they meet, so nothing is touched any more.
    assert run(vial_robot, hand, 0.5)[-1] is HandState.LOST


def test_fingers_respect_their_speed_and_limits(vial_robot):
    vial_robot.reset("ready")
    hand = HandController(vial_robot, CONFIG["hand"])
    hand.close(0.1)
    before = vial_robot.hand_targets_rad
    lower, upper = vial_robot.hand_limits_rad.T
    largest = CONFIG["hand"]["speed_rad_s"]["closing"] * vial_robot.model.opt.timestep
    for _ in range(500):
        hand.update()
        after = vial_robot.hand_targets_rad
        assert np.abs(after - before).max() <= largest + 1e-12
        assert ((after >= lower) & (after <= upper)).all()
        before = after


def test_object_hold_measures_motion_in_the_hand(vial_robot):
    vial_robot.reset("ready")
    vial_robot.set_object_pose("glass_vial", [0.0, 0.4, 0.1])
    hold = ObjectHold(vial_robot, "glass_vial")
    assert hold.slip_m() == pytest.approx(0.0, abs=1e-12)
    vial_robot.set_object_pose("glass_vial", [0.003, 0.4, 0.104], math.radians(10))
    assert hold.slip_m() == pytest.approx(0.005)
    assert hold.turn_rad() == pytest.approx(math.radians(10))
