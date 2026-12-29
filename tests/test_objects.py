import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from rivet.planning import CollisionChecker
from rivet.sim import MODELS_DIR, Robot, load_objects, sample_start_pose

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CONFIG = yaml.safe_load((CONFIGS / "objects.yaml").read_text(encoding="utf-8"))
OBJECTS = load_objects(CONFIG)
SCENE = "scenes/bench_empty.xml"


@pytest.fixture(scope="module")
def full_bench():
    return Robot(SCENE, list(OBJECTS))


@pytest.fixture
def robot(full_bench):
    full_bench.reset("ready")
    return full_bench


def half_extents(geom_type, size, rotation):
    """Half size of a geom along the world axes."""
    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        return np.abs(rotation) @ size
    along = np.abs(rotation[:, 2])
    if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return size[0] + size[1] * along
    assert geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER
    return size[0] * np.sqrt(np.maximum(0.0, 1 - along**2)) + size[1] * along


def contact_shape(robot, name):
    """Lowest and highest corner of the contact shape, relative to the object's origin."""
    model, data = robot.model, robot.data
    body = model.body(name).id
    geoms = [g for g in np.flatnonzero(model.geom_bodyid == body) if model.geom_contype[g]]
    centres = data.geom_xpos[geoms] - robot.object_pose(name)[0]
    halves = np.array(
        [half_extents(model.geom_type[g], model.geom_size[g], data.geom_xmat[g].reshape(3, 3)) for g in geoms]
    )
    return (centres - halves).min(axis=0), (centres + halves).max(axis=0)


def test_every_model_file_is_listed():
    assert {path.stem for path in (MODELS_DIR / "objects").glob("*.xml")} == set(OBJECTS)
    assert sum(not item.held_back for item in OBJECTS.values()) == 10
    assert sum(item.held_back for item in OBJECTS.values()) == 3


@pytest.mark.parametrize("name", OBJECTS)
def test_size_mass_and_origin_match_the_config(robot, name):
    item = OBJECTS[name]
    assert robot.model.body(name).mass[0] == pytest.approx(item.mass_kg)
    lowest, highest = contact_shape(robot, name)
    np.testing.assert_allclose(highest - lowest, item.size_m, atol=5e-4)
    np.testing.assert_allclose((lowest + highest)[:2] / 2, 0.0, atol=5e-4)
    assert lowest[2] == pytest.approx(0.0, abs=2e-5)


def test_objects_only_touch_the_bench_after_a_reset(robot):
    bench = robot.model.geom("bench_top").id
    robot.step(100)
    contacts = robot.data.contact.geom[: robot.data.ncon]
    assert len(contacts) >= len(OBJECTS)
    assert (contacts == bench).any(axis=1).all()


def test_objects_do_not_change_the_robot(robot):
    plain = Robot(SCENE)
    np.testing.assert_array_equal(robot.arm_positions_rad, plain.arm_positions_rad)
    np.testing.assert_array_equal(robot.hand_positions_rad, plain.hand_positions_rad)
    np.testing.assert_allclose(robot.site_pose("grasp_tcp")[0], plain.site_pose("grasp_tcp")[0])


def test_object_pose_is_set_and_read_back(robot):
    robot.data.joint("nut_free").qvel[:] = 1.0
    robot.set_object_pose("nut", [0.1, 0.4, 0.2], math.radians(90))
    position, rotation = robot.object_pose("nut")
    np.testing.assert_allclose(position, [0.1, 0.4, 0.2])
    np.testing.assert_allclose(rotation, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    np.testing.assert_array_equal(robot.data.joint("nut_free").qvel, 0.0)


@pytest.mark.parametrize("name", OBJECTS)
def test_start_poses_lie_in_the_band_and_on_the_bench(robot, name):
    rng = np.random.default_rng(0)
    near, far = CONFIG["placement"]["radius_range_m"]
    for _ in range(50):
        position, yaw = sample_start_pose(OBJECTS[name], robot, CONFIG["placement"], rng)
        assert near <= np.hypot(*position[:2]) <= far
        robot.set_object_pose(name, position, yaw)
        lowest, highest = contact_shape(robot, name)
        assert (position + lowest)[1] >= -0.07 and (position + highest)[1] <= 0.63


def test_same_seed_gives_the_same_start_pose(robot):
    first, second = (
        sample_start_pose(OBJECTS["pcb"], robot, CONFIG["placement"], np.random.default_rng(7)) for _ in range(2)
    )
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1] == second[1]


def test_objects_count_as_obstacles_for_planning(robot):
    planning = yaml.safe_load((CONFIGS / "planning.yaml").read_text(encoding="utf-8"))
    checker = CollisionChecker(
        robot, planning["clearance_m"], planning["joint_reach_m"], planning["max_motion_per_check_m"]
    )
    assert checker.is_free(robot.arm_positions_rad)
    hand, _ = robot.site_pose("grasp_tcp")
    robot.set_object_pose("enclosure", hand)
    checker.update_scene(robot)
    assert not checker.is_free(robot.arm_positions_rad)


def test_too_many_objects_are_rejected():
    with pytest.raises(ValueError, match="at most"):
        Robot(SCENE, ["nut"] * 15)
