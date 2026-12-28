import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from rivet.control import ArmLimits, IkSolver, LineTrajectory, downward_rotation, plan_line
from rivet.sim import ARM_JOINTS, Robot

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
UP_10_CM = np.array([0.0, 0.0, 0.1])


def load_config(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


MOTION = load_config("motion.yaml")
LIMITS = ArmLimits.from_config(MOTION["arm_limits"])


@pytest.fixture(scope="module")
def solver():
    return IkSolver(load_config("ik.yaml"))


@pytest.fixture(scope="module")
def robot():
    return Robot("scenes/bench_empty.xml")


def place_arm(robot, arm_positions_rad):
    for name, value in zip(ARM_JOINTS, arm_positions_rad):
        robot.data.joint(name).qpos = value
    mujoco.mj_forward(robot.model, robot.data)


def target_pose(radius_m, bearing_deg, roll_deg):
    bearing = math.radians(bearing_deg)
    target = np.array([-radius_m * math.sin(bearing), radius_m * math.cos(bearing), 0.025])
    return target, downward_rotation(math.radians(roll_deg))


def hover_pose(robot, solver, target, rotation):
    robot.reset("ready")
    return solver.solve_goal(target + UP_10_CM, rotation, robot.arm_positions_rad).arm_positions_rad


def line(solver, start_rad, begin, end, rotation, limits=LIMITS):
    return plan_line(solver, start_rad, begin, end, rotation, limits, **MOTION["line"])


def samples(trajectory, count=201):
    times = np.linspace(0.0, trajectory.duration_s, count)
    return times, *(np.array(v) for v in zip(*(trajectory.sample(t) for t in times)))


@pytest.mark.parametrize("roll_deg", [-120, 0, 90])
@pytest.mark.parametrize("bearing_deg", [-90, 0, 60])
@pytest.mark.parametrize("radius_m", [0.28, 0.43, 0.58])
def test_planned_hand_stays_on_the_line(solver, robot, radius_m, bearing_deg, roll_deg):
    target, rotation = target_pose(radius_m, bearing_deg, roll_deg)
    hover = target + UP_10_CM
    trajectory = line(solver, hover_pose(robot, solver, target, rotation), hover, target, rotation)
    heights = []
    for positions in samples(trajectory)[1]:
        place_arm(robot, positions)
        hand_position, hand_rotation = robot.site_pose("grasp_tcp")
        np.testing.assert_allclose(hand_position[:2], target[:2], atol=2e-4)
        np.testing.assert_allclose(hand_rotation, rotation, atol=1e-3)
        heights.append(hand_position[2])
    assert heights[0] == pytest.approx(hover[2], abs=2e-4)
    assert heights[-1] == pytest.approx(target[2], abs=2e-4)
    assert (np.diff(heights) < 1e-6).all()


def test_simulated_arm_goes_down_and_up_on_the_line(solver, robot):
    target, rotation = target_pose(0.43, 30, 45)
    hover = target + UP_10_CM
    above = hover_pose(robot, solver, target, rotation)
    down = line(solver, above, hover, target, rotation)
    below = down.sample(down.duration_s)[0]
    up = line(solver, below, target, hover, rotation)
    # The retreat ends where the approach began, so the elbow has not drifted.
    np.testing.assert_allclose(up.sample(up.duration_s)[0], above, atol=0.01)

    place_arm(robot, above)
    robot.set_arm_targets(above)
    dt = robot.model.opt.timestep
    for trajectory, end in ((down, target), (up, hover)):
        for i in range(1, math.ceil((trajectory.duration_s + 0.3) / dt) + 1):
            position, speed, _ = trajectory.sample(i * dt)
            robot.set_arm_targets(position, speed)
            robot.step()
            assert np.linalg.norm(robot.site_pose("grasp_tcp")[0][:2] - target[:2]) < 0.002
            assert robot.data.ncon == 0
        np.testing.assert_allclose(robot.site_pose("grasp_tcp")[0], end, atol=0.001)


@pytest.mark.parametrize("share", [1.0, 0.1], ids=["shortest duration", "slowed by the limits"])
def test_limits_and_duration(solver, robot, share):
    target, rotation = target_pose(0.28, 0, 0)
    limits = LIMITS.scaled(share)
    start = hover_pose(robot, solver, target, rotation)
    trajectory = line(solver, start, target + UP_10_CM, target, rotation, limits)
    times, positions, speeds, accelerations = samples(trajectory, 2001)
    assert (np.abs(speeds) <= limits.speed_rad_s * 1.001).all()
    assert (np.abs(accelerations) <= limits.acceleration_rad_s2 * 1.001).all()
    shortest = MOTION["line"]["min_duration_s"]
    assert trajectory.duration_s == shortest if share == 1.0 else trajectory.duration_s > shortest

    # Speed and acceleration are the derivatives of the position, and both start and end at zero.
    step = times[1]
    np.testing.assert_allclose(np.gradient(positions, step, axis=0)[2:-2], speeds[2:-2], atol=1e-4)
    np.testing.assert_allclose(np.gradient(speeds, step, axis=0)[2:-2], accelerations[2:-2], atol=1e-2)
    for values in (speeds, accelerations):
        np.testing.assert_allclose(values[[0, -1]], 0.0, atol=1e-9)
    np.testing.assert_array_equal(positions[0], start)


def test_line_that_leaves_the_workspace_is_refused(solver, robot):
    target, rotation = target_pose(0.55, 0, 0)
    hover = target + UP_10_CM
    start = hover_pose(robot, solver, target, rotation)
    assert line(solver, start, hover, hover + [0.0, 0.3, 0.0], rotation) is None


def test_start_away_from_the_line_is_rejected(solver, robot):
    target, rotation = target_pose(0.43, 0, 0)
    start = hover_pose(robot, solver, target, rotation)
    with pytest.raises(ValueError, match="start"):
        line(solver, start, target + UP_10_CM + [0.02, 0.0, 0.0], target, rotation)
    with pytest.raises(ValueError, match="longer than zero"):
        line(solver, start, target, target, rotation)


def test_too_few_poses_are_rejected():
    with pytest.raises(ValueError):
        LineTrajectory(np.zeros((2, len(ARM_JOINTS))), LIMITS, 1.0)
