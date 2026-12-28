from pathlib import Path

import numpy as np
import pytest
import yaml

from rivet.control import ArmLimits, JointTrajectory
from rivet.sim import ARM_JOINTS, Robot

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "motion.yaml"


@pytest.fixture(scope="module")
def limits():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return ArmLimits.from_config(config["arm_limits"])


def sample_all(trajectory, count=2001):
    times = np.linspace(0.0, trajectory.duration_s, count)
    samples = [trajectory.sample(t) for t in times]
    return times, *(np.array(values) for values in zip(*samples))


def test_config_speeds_match_the_design_limits(limits):
    np.testing.assert_allclose(np.degrees(limits.speed_rad_s), [90, 60, 90, 90, 120, 120, 120], atol=0.01)


def test_starts_and_stops_at_rest(limits):
    start, goal = np.full(7, -0.2), np.linspace(0.1, 0.7, 7)
    trajectory = JointTrajectory(start, goal, limits)
    for time_s, pose in ((-1.0, start), (0.0, start), (trajectory.duration_s, goal), (99.0, goal)):
        position, speed, acceleration = trajectory.sample(time_s)
        np.testing.assert_array_equal(position, pose)
        np.testing.assert_array_equal(speed, 0.0)
        np.testing.assert_array_equal(acceleration, 0.0)


@pytest.mark.parametrize("scale_rad", [0.01, 0.3, 2.0], ids=["short", "medium", "long"])
def test_uses_the_limits_fully_without_exceeding_them(limits, scale_rad):
    goal = scale_rad * np.random.default_rng(0).uniform(-1.0, 1.0, len(ARM_JOINTS))
    _, _, speeds, accelerations = sample_all(JointTrajectory(np.zeros(7), goal, limits))
    peak = max(
        (np.abs(speeds) / limits.speed_rad_s).max(),
        (np.abs(accelerations) / limits.acceleration_rad_s2).max(),
    )
    assert 0.999 <= peak <= 1.0 + 1e-9


def test_speed_and_acceleration_are_derivatives_of_position(limits):
    trajectory = JointTrajectory(np.zeros(7), np.linspace(-1.0, 1.0, 7), limits)
    times, positions, speeds, accelerations = sample_all(trajectory)
    np.testing.assert_allclose(np.gradient(positions, times, axis=0)[1:-1], speeds[1:-1], atol=1e-4)
    np.testing.assert_allclose(np.gradient(speeds, times, axis=0)[1:-1], accelerations[1:-1], atol=1e-3)


def test_no_motion_takes_no_time(limits):
    pose = np.full(7, 0.3)
    trajectory = JointTrajectory(pose, pose, limits)
    assert trajectory.duration_s == 0.0
    np.testing.assert_array_equal(trajectory.sample(0.0)[0], pose)


@pytest.mark.parametrize("bad_pose", [np.zeros(6), np.full(7, np.nan)], ids=["wrong length", "nan"])
def test_invalid_poses_are_rejected(limits, bad_pose):
    with pytest.raises(ValueError):
        JointTrajectory(np.zeros(7), bad_pose, limits)


def test_robot_follows_a_trajectory_without_contact(limits):
    robot = Robot("scenes/bench_empty.xml")
    robot.reset("ready")
    goal = robot.arm_positions_rad
    robot.reset("home")
    trajectory = JointTrajectory(robot.arm_positions_rad, goal, limits)
    dt = robot.model.opt.timestep
    for i in range(1, int((trajectory.duration_s + 0.5) / dt) + 1):
        robot.set_arm_targets(trajectory.sample(i * dt)[0])
        robot.step()
        assert robot.data.ncon == 0
    np.testing.assert_allclose(robot.arm_positions_rad, goal, atol=np.radians(0.5))
