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
    position = [radius_m * math.sin(bearing), radius_m * math.cos(bearing), 0.015]
    rotation = downward_rotation(math.radians(roll_deg))
    assert_reaches(robot, solver.solve(position, rotation, ready), position, rotation)


def test_recovers_poses_that_are_not_straight_down(solver, robot, ready):
    rng = np.random.default_rng(0)
    for _ in range(20):
        position, rotation = tcp_pose(robot, ready + rng.uniform(-0.3, 0.3, len(ARM_JOINTS)))
        assert_reaches(robot, solver.solve(position, rotation, ready), position, rotation)


def test_starts_from_the_straight_home_pose(solver, robot):
    position, rotation = [0.1, 0.4, 0.1], downward_rotation(0.0)
    assert_reaches(robot, solver.solve(position, rotation, np.zeros(7)), position, rotation)


def test_nearby_targets_give_nearby_solutions(solver, ready):
    arm = ready
    largest_change = []
    for x in np.arange(-0.2, 0.2, 0.005):
        solution = solver.solve([x, 0.4, 0.1], downward_rotation(0.0), arm)
        assert solution is not None
        largest_change.append(np.abs(solution.arm_positions_rad - arm).max())
        arm = solution.arm_positions_rad
    # The first solution is a real move away from `ready`; the rest are 5 mm steps.
    assert max(largest_change[1:]) < 0.1


def test_unreachable_target_gives_no_solution(solver, ready):
    assert solver.solve([0.0, 1.2, 0.1], downward_rotation(0.0), ready) is None


@pytest.mark.parametrize(
    "position, start",
    [([0.0, 0.4], np.zeros(7)), ([0.0, np.nan, 0.1], np.zeros(7)), ([0.0, 0.4, 0.1], np.zeros(6))],
    ids=["position length", "nan", "start length"],
)
def test_invalid_input_is_rejected(solver, position, start):
    with pytest.raises(ValueError):
        solver.solve(position, downward_rotation(0.0), start)
