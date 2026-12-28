import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from rivet.control import IkSolver, downward_rotation
from rivet.sim import ARM_JOINTS, Robot

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ik.yaml"


@pytest.fixture(scope="module")
def solver():
    return IkSolver(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def robot():
    return Robot("rivet.xml")


@pytest.fixture(scope="module")
def ready(robot):
    robot.reset("ready")
    return robot.arm_positions_rad


def tcp_pose(robot, arm_positions_rad):
    """Hand pose from the simulation model, independent of the solver."""
    for name, value in zip(ARM_JOINTS, arm_positions_rad):
        robot.data.joint(name).qpos = value
    mujoco.mj_forward(robot.model, robot.data)
    return robot.site_pose("grasp_tcp")


def assert_reaches(robot, solution, position, rotation):
    assert solution is not None
    reached_position, reached_rotation = tcp_pose(robot, solution.arm_positions_rad)
    np.testing.assert_allclose(reached_position, position, atol=2e-4)
    np.testing.assert_allclose(reached_rotation, rotation, atol=5e-4)
    lower, upper = robot.arm_limits_rad.T
    assert ((solution.arm_positions_rad >= lower) & (solution.arm_positions_rad <= upper)).all()


def test_downward_rotation_matches_ready(robot, ready):
    _, rotation = tcp_pose(robot, ready)
    np.testing.assert_allclose(downward_rotation(0.0), rotation, atol=1e-3)
    turned = downward_rotation(0.7)
    np.testing.assert_allclose(turned @ turned.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(turned) == pytest.approx(1.0)


@pytest.mark.parametrize("roll_deg", [-170, -90, 0, 90, 180])
@pytest.mark.parametrize("bearing_deg", [-100, -45, 0, 45, 100])
@pytest.mark.parametrize("radius_m", [0.28, 0.43, 0.58])
def test_reaches_the_placement_band(solver, robot, ready, radius_m, bearing_deg, roll_deg):
    bearing = math.radians(bearing_deg)
    position = [radius_m * math.sin(bearing), radius_m * math.cos(bearing), 0.025]
    rotation = downward_rotation(math.radians(roll_deg))
    assert_reaches(robot, solver.solve_goal(position, rotation, ready), position, rotation)


def test_recovers_poses_that_are_not_straight_down(solver, robot, ready):
    rng = np.random.default_rng(0)
    for _ in range(20):
        position, rotation = tcp_pose(robot, ready + rng.uniform(-0.3, 0.3, len(ARM_JOINTS)))
        assert_reaches(robot, solver.solve_goal(position, rotation, ready), position, rotation)


def test_starts_from_the_straight_home_pose(solver, robot):
    position, rotation = [0.1, 0.4, 0.1], downward_rotation(0.0)
    assert_reaches(robot, solver.solve_goal(position, rotation, np.zeros(7)), position, rotation)


@pytest.mark.parametrize(
    "x, y, roll_deg",
    [(0.35, -0.065, 177), (-0.18, 0.22, -168), (-0.48, 0.18, -134), (-0.25, 0.38, -179)],
)
def test_goal_replaces_a_bad_elbow_with_a_retry(solver, robot, ready, x, y, roll_deg):
    # From `ready` alone, these targets end with the elbow far from its preferred position.
    position, rotation = [x, y, 0.025], downward_rotation(math.radians(roll_deg))
    solution = solver.solve_goal(position, rotation, ready)
    assert_reaches(robot, solution, position, rotation)
    assert solution.attempts > 1
    assert solution.elbow_preferred
    assert abs(solution.arm_positions_rad[ARM_JOINTS.index("upper_arm_roll")]) <= math.radians(15)


def test_goal_marks_the_best_solution_if_no_elbow_is_preferred(robot, ready):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["max_elbow_deviation_rad"] = -1.0  # no elbow can satisfy this
    position, rotation = [-0.18, 0.22, 0.025], downward_rotation(math.radians(-168))
    solution = IkSolver(config).solve_goal(position, rotation, ready)
    assert_reaches(robot, solution, position, rotation)
    assert not solution.elbow_preferred
    assert solution.attempts == 4
    assert solution.elbow_deviation_rad < math.radians(15)


def follow_line(solver, start_arm, points, rotation):
    arms = [start_arm]
    for point in points:
        solution = solver.follow(point, rotation, arms[-1])
        assert solution is not None, f"stopped at {point}"
        assert solution.attempts == 1
        arms.append(solution.arm_positions_rad)
    return np.array(arms)


@pytest.mark.parametrize("roll_deg", [0, 60, 170])
@pytest.mark.parametrize("direction", ["vertical", "sideways"])
def test_following_a_line_does_not_jump(solver, robot, ready, direction, roll_deg):
    rotation = downward_rotation(math.radians(roll_deg))
    steps = np.arange(0.0, 0.1001, 0.002)
    if direction == "vertical":
        points = [[0.2, 0.35, 0.125 - s] for s in steps]
    else:
        points = [[-0.05 + s, 0.4, 0.1] for s in steps]
    start = solver.solve_goal(points[0], rotation, ready).arm_positions_rad
    arms = follow_line(solver, start, points[1:], rotation)
    # 2 mm at the shortest reach (0.26 m) turns a joint by less than 0.01 rad, with room for the wrist.
    assert np.abs(np.diff(arms, axis=0)).max() < 0.03
    for point, arm in zip(points[1:], arms[1:]):
        np.testing.assert_allclose(tcp_pose(robot, arm)[0], point, atol=2e-4)


def test_following_keeps_an_elbow_that_is_not_preferred(solver, robot, ready):
    # Swing the elbow out at a fixed hand pose, then follow a line from there.
    position, rotation = np.array([0.1, 0.4, 0.125]), downward_rotation(0.0)
    arm = solver.solve_goal(position, rotation, ready).arm_positions_rad
    roll = ARM_JOINTS.index("upper_arm_roll")
    for _ in range(20):
        arm = swing_elbow(solver, arm, position, rotation)
    assert abs(arm[roll]) > 0.5
    points = [position - [0.0, 0.0, s] for s in np.arange(0.002, 0.1001, 0.002)]
    arms = follow_line(solver, arm, points, rotation)
    assert np.abs(np.diff(arms, axis=0)).max() < 0.03
    assert np.abs(arms[:, roll]).min() > 0.3


def swing_elbow(solver, arm, position, rotation):
    """Turn the upper arm a little and let the solver restore the hand pose."""
    moved = arm.copy()
    moved[ARM_JOINTS.index("upper_arm_roll")] += 0.05
    return solver.follow(position, rotation, moved).arm_positions_rad


def test_following_refuses_a_jump(solver, ready):
    rotation = downward_rotation(0.0)
    assert solver.solve_goal([0.35, 0.2, 0.1], rotation, ready) is not None
    assert solver.follow([0.35, 0.2, 0.1], rotation, ready) is None


def test_unreachable_target_gives_no_solution(solver, ready):
    assert solver.solve_goal([0.0, 1.2, 0.1], downward_rotation(0.0), ready) is None
    assert solver.follow([0.0, 1.2, 0.1], downward_rotation(0.0), ready) is None


@pytest.mark.parametrize(
    "position, start",
    [([0.0, 0.4], np.zeros(7)), ([0.0, np.nan, 0.1], np.zeros(7)), ([0.0, 0.4, 0.1], np.zeros(6))],
    ids=["position length", "nan", "start length"],
)
def test_invalid_input_is_rejected(solver, position, start):
    with pytest.raises(ValueError):
        solver.solve_goal(position, downward_rotation(0.0), start)
