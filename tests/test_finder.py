"""Camera geometry, answers and network for finding objects in images."""

from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from rivet.data import Episode, EpisodeWriter
from rivet.data.episodes import encode_image
from rivet.envs import STATE_SIZES
from rivet.policy.images import CELL, SPOTS, Cameras, Findings, ObjectFinder
from rivet.policy.finder_training import (
    FinderSamples,
    change_images,
    direction_code,
    kind_of,
    load_finder,
    train_finder,
)
from rivet.policy.tracker import ObjectTracker
from rivet.sim import Robot

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
ARM = np.array([0.0, 0.6, 0.0, 1.5, 0.0, 1.04, 0.0])


def load(name):
    return yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


OBSERVATION, CONFIG = load("observation"), load("finder")
CAMERAS = Cameras(OBSERVATION)


@pytest.mark.parametrize("camera", ["wrist_cam", "overhead_cam"])
def test_views_match_the_simulated_cameras_and_projection_can_be_undone(camera):
    robot = Robot("scenes/bench_tasks.xml")
    view = CAMERAS.view(camera, robot.arm_positions_rad)
    np.testing.assert_allclose(view.position_m, robot.data.camera(camera).xpos, atol=1e-9)
    np.testing.assert_allclose(view.rotation.ravel(), robot.data.camera(camera).xmat, atol=1e-9)
    width, height = view.size
    pixels = np.array([[width / 2, height / 2], [10.0, 20.0], [width - 9.0, height - 30.0]])
    points = view.on_plane(pixels, 0.0)
    np.testing.assert_allclose(points[:, 2], 0.0, atol=1e-9)
    back, inside = view.project(points)
    np.testing.assert_allclose(back, pixels, atol=1e-6)
    assert inside.all()


def test_points_outside_the_image_or_behind_the_camera_are_not_inside():
    view = CAMERAS.view("overhead_cam", ARM)
    _, inside = view.project(np.array([[0.0, 0.28, 0.0], [5.0, 0.0, 0.0], [0.0, 0.28, 3.0]]))
    assert inside.tolist() == [True, False, False]


def test_every_kind_that_can_appear_has_a_symmetry():
    objects = load("objects")["objects"]
    assert set(CONFIG["symmetry"]) == {kind for kind, entry in objects.items() if entry["set"] == "training"}


def test_directions_that_look_the_same_have_the_same_code():
    np.testing.assert_allclose(direction_code(np.array(0.3), 2), direction_code(np.array(0.3 + np.pi), 2), atol=1e-12)
    assert np.linalg.norm(direction_code(np.array(0.3), 1) - direction_code(np.array(0.3 + np.pi), 1)) > 1
    assert not direction_code(np.array(0.3), 0).any()


def test_copies_have_the_kind_of_their_name():
    kinds = ("nut", "hex_key")
    names = ("nut", "nut_2", "hex_key", "hex_key_1")
    assert [kind_of(name, kinds) for name in names] == ["nut", "nut", "hex_key", "hex_key"]
    with pytest.raises(ValueError, match="unknown"):
        kind_of("bolt", kinds)


def test_shifted_images_keep_their_answers():
    torch.manual_seed(0)
    image = torch.zeros(20, 32, 48, 3, dtype=torch.uint8)
    image[:, 10, 20] = 255
    pixel = torch.tensor([[20.5, 10.5], [1.0, 1.0]]).expand(20, 2, 2).clone()
    batch = {"image": image, "kind": torch.zeros(20, 2, dtype=torch.long), "pixel": pixel}
    change_images(batch, 5, 0.0, 0.0)
    assert batch["image"].shape == image.shape
    for number in range(20):
        row, column = divmod(int(batch["image"][number, :, :, 0].argmax()), 48)
        assert batch["pixel"][number, 0].tolist() == [column + 0.5, row + 0.5]
    lost = (batch["pixel"][:, 1] < 0).any(-1)
    assert lost.any() and torch.equal(batch["kind"][:, 1] == -1, lost)


def test_a_finder_learns_places_directions_and_absence():
    torch.manual_seed(0)
    model = ObjectFinder(("bar", "dot"), (8, 16, 16, 16))
    optimizer = torch.optim.AdamW(model.parameters(), 5e-3)

    def draw(count):
        image = torch.zeros(count, 32, 48, 3, dtype=torch.uint8)
        x, y = torch.randint(8, 40, (count,)), torch.randint(8, 24, (count,))
        upright = torch.rand(count) < 0.5
        for i in range(count):
            wide, high = (1, 5) if upright[i] else (5, 1)
            image[i, y[i] - high : y[i] + high + 1, x[i] - wide : x[i] + wide + 1] = 255
        direction = torch.where(upright[:, None], torch.tensor([-1.0, 0.0]), torch.tensor([1.0, 0.0]))
        return image, torch.stack([x, y], -1).float() + 0.5, direction

    for _ in range(150):
        image, pixel, direction = draw(16)
        kind = torch.zeros(16, 1, dtype=torch.long)
        answers = {"kind": kind, "pixel": pixel[:, None], "direction": direction[:, None]}
        optimizer.zero_grad()
        sum(model.loss(image, answers).values()).backward()
        optimizer.step()
    image, pixel, direction = draw(64)
    found = model.eval().find(image)
    assert (found.pixels[:, 0, 0] - pixel).norm(dim=-1).median() < CELL / 2
    assert ((found.direction[:, 0, 0] * direction).sum(-1) > 0.7).float().mean() > 0.9
    assert found.confidence[:, 0, 0].min() > 0.5 > 0.2 > found.confidence[:, 1, 0].max()


def test_training_writes_its_logs_and_a_finder_that_only_takes_images(tmp_path):
    robot = Robot("scenes/bench_tasks.xml", {"nut": "nut"})
    length = 12
    state = {name: np.zeros((length, size), np.float32) for name, size in STATE_SIZES.items()}
    state["arm_positions_rad"][:] = robot.arm_positions_rad
    poses = np.tile(np.array([0.1, 0.4, 0.0, 1, 0, 0, 0], np.float32), (length, 1, 1))
    picture = encode_image(np.random.default_rng(0).integers(0, 255, (128, 192, 3), np.uint8), quality=90)
    info = {
        "seed": 1, "move": 0, "task": "fetch", "command_kind": "nut", "command_place": "hand_over_zone",
        "object": "nut", "kind": "nut", "place": "hand_over_zone", "objects": ["nut"],
    }  # fmt: skip
    episode = Episode(info, np.zeros((length, 15), np.float32), state, {"overhead_cam": [picture] * length}, poses)
    with EpisodeWriter(tmp_path / "data.h5", {}) as writer:
        writer.add(1, {"problem": ""}, [episode])
    config = {**CONFIG, "channels": [8, 8, 8, 8]}
    config["training"] = {**CONFIG["training"], "steps": 2, "batch_size": 4, "log_every": 1, "validate_every": 2}
    samples = FinderSamples(tmp_path / "data.h5", "overhead_cam", config, OBSERVATION)
    sample = samples[0]
    place = CAMERAS.view("overhead_cam", ARM).on_plane(sample["pixel"][:1], 0.0)[0]
    np.testing.assert_allclose(place, [0.1, 0.4, 0.0], atol=1e-4)
    train_finder(tmp_path / "run", config, samples, samples)
    assert len((tmp_path / "run" / "training.csv").read_text().splitlines()) == 3
    found = load_finder(tmp_path / "run" / "finder.pt").find(torch.zeros(2, 128, 192, 3))
    assert found.pixels.shape == (2, 10, SPOTS, 2)


def seen(camera_view, place, yaw, order, confidence):
    """Findings of a camera that sees one object of the kind at row 0 of the kinds exactly right."""
    kinds = len(CONFIG["symmetry"])
    pixel, _ = camera_view.project(np.array([[*place, 0.0]]))
    code = direction_code(np.array(yaw), order)
    return Findings(
        torch.tensor(pixel).float().expand(1, kinds, 1, 2),
        torch.tensor(code).float().expand(1, kinds, 1, 2),
        torch.full((1, kinds, 1), confidence),
    )


def test_the_tracker_remembers_prefers_the_wrist_and_follows_the_hand():
    tracker = ObjectTracker(CONFIG, OBSERVATION)
    tracker.start("screwdriver")
    observation = {"arm_positions_rad": ARM, "finger_touch_n": np.zeros(3)}
    top, wrist = (CAMERAS.view(camera, ARM) for camera in ("overhead_cam", "wrist_cam"))
    hidden = seen(wrist, (0.0, 0.4), 0.0, 1, 0.0)
    found = tracker.update(observation, {"overhead_cam": seen(top, (0.10, 0.40), 0.5, 1, 0.9), "wrist_cam": hidden})
    np.testing.assert_allclose(found.position_m, [0.10, 0.40, 0.0], atol=1e-4)
    np.testing.assert_allclose(found.direction, [np.cos(0.5), np.sin(0.5)], atol=1e-4)
    # The arm hides it: the last place stays.
    unsure = {"overhead_cam": seen(top, (0.3, 0.2), 2.0, 1, 0.05), "wrist_cam": hidden}
    np.testing.assert_allclose(tracker.update(observation, unsure).position_m, [0.10, 0.40, 0.0], atol=1e-4)
    # The wrist camera sees it a little elsewhere, and is believed.
    both = {"overhead_cam": seen(top, (0.10, 0.40), 0.5, 1, 0.9), "wrist_cam": seen(wrist, (0.0, 0.41), 0.0, 1, 0.9)}
    np.testing.assert_allclose(tracker.update(observation, both).position_m, [0.0, 0.41, 0.0], atol=1e-4)
    # Held by the fingers, it moves with the hand, whatever the cameras say.
    held = {**observation, "finger_touch_n": np.ones(3)}
    begin = tracker.update(held, both)
    turned = {**held, "arm_positions_rad": ARM + [0.4, 0, 0, 0, 0, 0, 0]}
    moved = tracker.update(turned, unsure)
    c, s = np.cos(0.4), np.sin(0.4)
    around = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(moved.position_m[:2], around @ begin.position_m[:2], atol=1e-6)
    np.testing.assert_allclose(moved.direction, around @ begin.direction, atol=1e-6)


@pytest.mark.parametrize(("touch", "held"), [((1.0, 0.0, 0.0), False), ((4.0, 4.0, 0.0), True)])
def test_two_fingers_are_enough_to_hold_an_object(touch, held):
    tracker = ObjectTracker(CONFIG, OBSERVATION)
    tracker.start("pcb")
    observation = {"arm_positions_rad": ARM, "finger_touch_n": np.zeros(3)}
    views = {camera: CAMERAS.view(camera, ARM) for camera in ("overhead_cam", "wrist_cam")}
    first = {camera: seen(view, (0.0, 0.41), 0.0, 1, 0.9) for camera, view in views.items()}
    tracker.update(observation, first)
    # The cameras say that it moved. A held object stays where it is in the hand.
    later = {camera: seen(view, (0.05, 0.41), 0.0, 1, 0.9) for camera, view in views.items()}
    found = tracker.update({**observation, "finger_touch_n": np.array(touch)}, later)
    assert (abs(found.position_m[0]) < 1e-4) == held
