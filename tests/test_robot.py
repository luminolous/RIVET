import mujoco
import numpy as np
import pytest

from rivet.sim import ARM_JOINTS, HAND_JOINTS, Robot
from rivet.sim.robot import _without_prefix_warning

SCENES = ("rivet.xml", "scenes/bench.xml", "scenes/bench_empty.xml", "scenes/bench_tasks.xml")


@pytest.fixture(scope="module", params=SCENES)
def shared_robot(request):
    return Robot(request.param)


@pytest.fixture
def robot(shared_robot):
    shared_robot.reset("ready")
    return shared_robot


def test_loads_from_any_working_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert Robot("scenes/bench_empty.xml").model.nu == len(ARM_JOINTS) + len(HAND_JOINTS)


def test_state_matches_named_joints(robot):
    # Distinct values expose any mix-up between joints.
    robot.data.qpos[:] = np.arange(robot.model.nq)
    robot.data.qvel[:] = np.arange(robot.model.nv)
    for names, positions, speeds in (
        (ARM_JOINTS, robot.arm_positions_rad, robot.arm_speeds_rad_s),
        (HAND_JOINTS, robot.hand_positions_rad, robot.hand_speeds_rad_s),
    ):
        assert positions.tolist() == [robot.data.joint(n).qpos[0] for n in names]
        assert speeds.tolist() == [robot.data.joint(n).qvel[0] for n in names]


def test_targets_reach_the_actuator_of_each_joint(robot):
    arm = np.linspace(0.1, 0.7, len(ARM_JOINTS))
    hand = np.linspace(0.1, 0.6, len(HAND_JOINTS))
    robot.set_arm_targets(arm)
    robot.set_hand_targets(hand)
    for name, target in zip(ARM_JOINTS + HAND_JOINTS, np.concatenate([arm, hand])):
        actuator = next(
            a
            for a in range(robot.model.nactuator)
            if robot.model.actuator_trnid[a, 0] == robot.model.joint(name).id
        )
        assert robot.data.actuator(actuator).ctrl[0] == target
    np.testing.assert_array_equal(robot.arm_targets_rad, arm)
    np.testing.assert_array_equal(robot.hand_targets_rad, hand)


def test_limits_match_the_robot_reference(robot):
    expected_deg = [170, 105, 170, 130, 170, 110, 175]
    np.testing.assert_allclose(np.degrees(robot.arm_limits_rad[:, 1]), expected_deg)
    np.testing.assert_allclose(np.degrees(robot.arm_limits_rad[:, 0]), np.negative(expected_deg))
    np.testing.assert_allclose(np.degrees(robot.hand_limits_rad), [[-30, 85], [-40, 100]] * 3)


@pytest.mark.parametrize(
    "bad_target",
    [np.full(7, 3.2), np.full(7, np.nan), np.zeros(6)],
    ids=["outside limits", "nan", "wrong length"],
)
def test_invalid_arm_targets_are_rejected(robot, bad_target):
    before = robot.arm_targets_rad
    with pytest.raises(ValueError):
        robot.set_arm_targets(bad_target)
    np.testing.assert_array_equal(robot.arm_targets_rad, before)


def test_unknown_keyframe_is_rejected(robot):
    with pytest.raises(KeyError, match="available"):
        robot.reset("missing")


def test_ready_pose_points_the_hand_straight_down(robot):
    position, rotation = robot.site_pose("grasp_tcp")
    # Computed by hand from the link lengths and the pitch angles 20, 95 and 65 degrees.
    np.testing.assert_allclose(position, [0.0, 0.3813, 0.1569], atol=1e-3)
    np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, -1.0], atol=1e-3)


@pytest.mark.parametrize("keyframe", ["home", "ready"])
def test_keyframes_are_free_of_contact_on_the_empty_bench(keyframe):
    robot = Robot("scenes/bench_empty.xml")
    robot.reset(keyframe)
    assert robot.data.ncon == 0


def test_robot_follows_a_small_target_change(robot):
    target = robot.arm_positions_rad + np.radians(2.0)
    robot.set_arm_targets(target)
    robot.step(1000)
    np.testing.assert_allclose(robot.arm_positions_rad, target, atol=np.radians(0.5))
    np.testing.assert_allclose(robot.arm_speeds_rad_s, 0.0, atol=0.01)


def tracking_lag(robot, with_speeds):
    """Largest distance to a steadily moving target, per joint, once the start has settled."""
    robot.reset("ready")
    start, speeds = robot.arm_positions_rad, np.full(len(ARM_JOINTS), 0.3)
    lag = np.zeros(len(ARM_JOINTS))
    for i in range(1, 501):
        time_s = i * robot.model.opt.timestep
        target = start + speeds * time_s
        robot.set_arm_targets(target, speeds if with_speeds else None)
        robot.step()
        if time_s > 0.5:
            lag = np.maximum(lag, np.abs(target - robot.arm_positions_rad))
    return lag


def test_planned_speeds_remove_most_of_the_servo_lag():
    robot = Robot("rivet.xml")
    assert (tracking_lag(robot, True) < 0.2 * tracking_lag(robot, False)).all()


def test_moved_ahead_targets_stay_inside_the_limits(robot):
    lower, upper = robot.arm_limits_rad.T
    robot.set_arm_targets(upper, np.ones(len(ARM_JOINTS)))
    np.testing.assert_array_equal(robot.arm_targets_rad, upper)
    robot.set_arm_targets(lower, -np.ones(len(ARM_JOINTS)))
    np.testing.assert_array_equal(robot.arm_targets_rad, lower)


@pytest.mark.parametrize("bad_speeds", [np.zeros(6), np.full(7, np.nan)], ids=["wrong length", "nan"])
def test_invalid_arm_speeds_are_rejected(robot, bad_speeds):
    before = robot.arm_targets_rad
    with pytest.raises(ValueError):
        robot.set_arm_targets(np.zeros(len(ARM_JOINTS)), bad_speeds)
    np.testing.assert_array_equal(robot.arm_targets_rad, before)


def test_copies_of_one_object_are_independent():
    robot = Robot("scenes/bench_empty.xml", {"screw_1": "screw", "screw_2": "screw", "nut": "nut"})
    assert robot.objects == ("screw_1", "screw_2", "nut")
    robot.set_object_pose("screw_1", [0.1, 0.4, 0.0])
    robot.set_object_pose("screw_2", [-0.1, 0.4, 0.0], 1.0)
    robot.step(100)
    np.testing.assert_allclose(robot.object_pose("screw_1")[0], [0.1, 0.4, 0.0], atol=1e-3)
    np.testing.assert_allclose(robot.object_pose("screw_2")[0], [-0.1, 0.4, 0.0], atol=1e-3)
    assert robot.model.body("screw_1").mass[0] == robot.model.body("screw_2").mass[0] > 0


def test_loading_prints_no_warnings(capfd, recwarn):
    Robot("scenes/bench.xml", ["nut"])
    assert "WARNING" not in capfd.readouterr().err
    assert not recwarn.list


def test_other_mujoco_warnings_still_show(capfd):
    with _without_prefix_warning():
        mujoco.get_mju_user_warning()("something else")
    assert "something else" in capfd.readouterr().err
    assert mujoco.get_mju_user_warning() is None
