"""Camera images and robot state for the policy. These tests render small images without a window."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rivet.envs import STATE_SIZES, Observer
from rivet.sim import Robot

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "observation.yaml").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def robot():
    return Robot("scenes/bench_tasks.xml", ["nut", "pcb"])


@pytest.fixture(scope="module")
def observer(robot):
    with Observer(robot, CONFIG) as observer:
        yield observer



def test_images_have_the_configured_size(observer):
    images = observer.images()
    assert set(images) == set(CONFIG["cameras"])
    for name, image in images.items():
        width, height = CONFIG["cameras"][name]["image_size"]
        assert image.shape == (height, width, 3) and image.dtype == np.uint8
        assert image.std() > 10  # not an empty picture


def test_overhead_image_shows_the_whole_bench_the_right_way_round(robot, observer):
    # In the image, the user's left is on the left and the user stands below.
    robot.reset()
    robot.set_object_pose("nut", [0.26, 0.17, 0.0])
    robot.set_object_pose("pcb", [-0.2, 0.55, 0.0])
    ids = observer.geom_ids()["overhead_cam"]
    height, width = ids.shape
    centres = {}
    for name in ("nut", "pcb", "left_bin", "right_bin"):
        body = robot.model.body(name).id
        rows, columns = np.nonzero((ids >= 0) & (robot.model.geom_bodyid[ids] == body))
        assert len(rows) >= 8, name
        centres[name] = rows.mean() / height, columns.mean() / width
        assert 0 < rows.min() and rows.max() < height - 1, name
        assert 0 < columns.min() and columns.max() < width - 1, name
    assert centres["left_bin"][1] < 0.5 < centres["right_bin"][1]
    assert centres["nut"][1] < 0.5 < centres["pcb"][1]
    assert centres["nut"][0] < centres["pcb"][0]


def test_wrist_image_follows_the_hand(robot, observer):
    robot.reset()
    robot.set_object_pose("pcb", [-0.4, 0.5, 0.0])
    hand, _ = robot.site_pose("grasp_tcp")
    robot.set_object_pose("nut", [hand[0], hand[1], 0.0])
    near = observer.geom_ids()["wrist_cam"]
    nut = robot.model.body("nut").id
    assert (robot.model.geom_bodyid[near[near >= 0]] == nut).sum() > 100
    robot.set_object_pose("nut", [hand[0] + 0.4, hand[1], 0.0])
    far = observer.geom_ids()["wrist_cam"]
    assert not (robot.model.geom_bodyid[far[far >= 0]] == nut).any()


def test_colours_come_back_after_geom_ids(observer):
    before = observer.images()["overhead_cam"]
    observer.geom_ids()
    np.testing.assert_array_equal(observer.images()["overhead_cam"], before)


def test_state_has_the_documented_parts_and_no_object_poses(robot, observer):
    robot.reset()
    state = observer.state()
    assert {name: values.shape for name, values in state.items()} == {n: (s,) for n, s in STATE_SIZES.items()}
    assert all(np.isfinite(values).all() for values in state.values())
    robot.set_object_pose("nut", [0.2, 0.3, 0.0])
    robot.set_object_pose("pcb", [-0.2, 0.3, 0.0])
    moved = observer.state()
    for name in STATE_SIZES:  # moving objects around must not show in the state
        np.testing.assert_allclose(moved[name], state[name], atol=1e-9)


def test_state_is_a_copy(robot, observer):
    robot.reset()
    state = observer.state()
    before = {name: values.copy() for name, values in state.items()}
    robot.set_arm_targets(robot.arm_positions_rad + 0.05)
    robot.step(50)
    for name in STATE_SIZES:
        np.testing.assert_array_equal(state[name], before[name])


def test_wrong_settings_are_refused(robot):
    with pytest.raises(KeyError):
        Observer(robot, {"cameras": {"no_cam": {"render_size": [32, 32], "image_size": [32, 32]}}})
    with pytest.raises(ValueError, match="larger"):
        Observer(robot, {"cameras": {"wrist_cam": {"render_size": [32, 32], "image_size": [64, 32]}}})
