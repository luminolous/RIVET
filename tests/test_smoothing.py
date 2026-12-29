"""Smooth motion between joint targets that arrive ten times per second."""

import numpy as np
import pytest

from rivet.control import TargetSmoother

PERIOD_S = 0.1
SPEED, ACCELERATION = 1.5, 3.0


def run(targets, start=0.0, limits=(-3.0, 3.0)):
    """Position over time, sampled every 2 ms."""
    smoother = TargetSmoother([start], [SPEED], [ACCELERATION], [limits], PERIOD_S)
    positions = [start]
    for target in targets:
        smoother.add([target])
        positions += [smoother.sample(t)[0][0] for t in np.arange(1, 51) * 0.002]
    return np.array(positions)


@pytest.mark.parametrize("goal", [0.02, 0.3, 2.0, -2.0])
def test_a_jump_is_followed_within_the_limits_and_without_overshoot(goal):
    positions = run([goal] * 40)
    speeds = np.diff(positions) / 0.002
    assert positions[-1] == pytest.approx(goal, abs=1e-6)
    assert np.abs(positions).max() <= abs(goal) + 1e-9
    assert np.abs(speeds).max() <= SPEED + 1e-6
    assert np.abs(np.diff(speeds) / 0.002).max() <= ACCELERATION + 1e-3


def test_random_targets_stay_within_all_limits():
    rng = np.random.default_rng(0)
    positions = run(rng.uniform(-1.0, 1.0, 300), limits=(-0.5, 0.5))
    speeds = np.diff(positions) / 0.002
    assert np.abs(positions).max() <= 0.5 + 1e-9
    assert np.abs(speeds).max() <= SPEED + 1e-6


def test_a_motion_within_the_limits_is_kept():
    times = np.arange(0, 60) * PERIOD_S
    wanted = 0.4 * (1 - np.cos(1.5 * times))  # at most 0.6 rad/s and 0.9 rad/s^2
    positions = run(wanted[1:])
    fine = np.arange(len(positions)) * 0.002
    trailing = 0.4 * (1 - np.cos(1.5 * np.maximum(0.0, fine - PERIOD_S / 2)))
    np.testing.assert_allclose(positions, trailing, atol=0.002)


def test_speed_matches_the_position():
    smoother = TargetSmoother([0.0], [SPEED], [ACCELERATION], [[-3, 3]], PERIOD_S)
    smoother.add([0.02])
    smoother.add([0.05])
    before, after = smoother.sample(0.0499)[0], smoother.sample(0.0501)[0]
    np.testing.assert_allclose(smoother.sample(0.05)[1], (after - before) / 0.0002, rtol=1e-6)
