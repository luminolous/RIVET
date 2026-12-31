import math
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from rivet.sim import Robot, load_objects
from rivet.grasping import load_grasps
from rivet.tasks import MODES, TASKS, Command, load_layout, sample_scene
from rivet.tasks.scenes import _distance_m, _outline

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CONFIG = yaml.safe_load((CONFIGS / "tasks.yaml").read_text(encoding="utf-8"))
LAYOUT = load_layout(CONFIG)
ITEMS = {
    name: item
    for name, item in load_objects(yaml.safe_load((CONFIGS / "objects.yaml").read_text(encoding="utf-8"))).items()
    if not item.held_back
}
GRASPS = load_grasps(yaml.safe_load((CONFIGS / "grasping.yaml").read_text(encoding="utf-8")))
SCENE = "scenes/bench_tasks.xml"
SEEDS = range(40)


def scene(task, seed, mode="some"):
    return sample_scene(task, LAYOUT, ITEMS, GRASPS, CONFIG["scenes"], np.random.default_rng(seed), mode)


def corners(item, slot):
    """Corners of the object's outline on the bench."""
    (x, y, _), yaw = slot
    c, s = math.cos(yaw), math.sin(yaw)
    half = item.size_m[:2] / 2
    return [
        (x + c * a - s * b, y + s * a + c * b)
        for a, b in half * [[1, 1], [1, -1], [-1, 1], [-1, -1]]
    ]


@pytest.fixture(scope="module")
def bench():
    return Robot(SCENE)


def test_places_match_the_scene(bench):
    for name, place in LAYOUT.places.items():
        body = bench.model.body(name)
        np.testing.assert_allclose(body.pos, [*place.centre_m, 0.0])
        if name in LAYOUT.bins:
            for wall, axis, sign in (("left", 0, 1), ("right", 0, -1), ("front", 1, 1), ("back", 1, -1)):
                geom = bench.model.geom(f"{name}_wall_{wall}")
                inner = geom.pos[axis] - sign * geom.size[axis]
                assert inner == pytest.approx(sign * place.size_m[axis] / 2)
        else:
            suffix = "mark" if name == "hand_over_zone" else "mat"
            np.testing.assert_allclose(2 * bench.model.geom(f"{name}_{suffix}").size[:2], place.size_m)


def test_drawn_slots_lie_under_the_objects(bench):
    for place, count in (("tool_rack", 3), ("shelf", 3)):
        drawn = [tuple(bench.model.geom(f"{place}_slot_{i}").pos[:2]) for i in range(1, count + 1)]
        used = [tuple(LAYOUT.relative_slots[k][0, :2]) for k, home in LAYOUT.homes.items() if home == place]
        np.testing.assert_allclose(sorted(drawn), sorted(used))


def test_only_bin_walls_can_be_touched(bench):
    model = bench.model
    for name in LAYOUT.places:
        for geom in np.flatnonzero(model.geom_bodyid == model.body(name).id):
            assert bool(model.geom_contype[geom]) == ("_wall_" in model.geom(geom).name)


def test_every_training_object_has_a_home():
    assert set(LAYOUT.homes) == set(ITEMS)
    assert LAYOUT.sortable == ("screw", "nut", "pcb", "enclosure")


@pytest.mark.parametrize("kind", ITEMS)
def test_objects_in_slots_lie_inside_their_place(kind):
    places = {LAYOUT.homes[kind], *(LAYOUT.bins if kind in LAYOUT.sortable else ()), "hand_over_zone"}
    for place in places:
        for slot in LAYOUT.slots(kind, place):
            assert all(LAYOUT.places[place].contains(corner) for corner in corners(ITEMS[kind], slot))


def test_objects_do_not_get_slots_in_foreign_places():
    with pytest.raises(ValueError, match="no slot"):
        LAYOUT.slots("pliers", "left_bin")
    with pytest.raises(ValueError, match="no slot"):
        LAYOUT.slots("screw", "shelf")


@pytest.mark.parametrize("task", TASKS)
def test_random_scenes_keep_the_rules(task):
    rules = CONFIG["scenes"]
    zone = LAYOUT.places["hand_over_zone"]
    for seed in SEEDS:
        drawn = scene(task, seed)
        copies = Counter(drawn.kinds.values())
        assert rules["object_count"][0] <= len(drawn.kinds) <= rules["object_count"][1]
        assert all(count <= rules["max_copies"].get(kind, 1) for kind, count in copies.items())
        assert set(drawn.starts) == set(drawn.kinds)
        if task == "tidy":
            assert drawn.command.kind is drawn.command.place is None
        else:
            assert LAYOUT.slots(drawn.command.kind, drawn.command.place)
            assert copies[drawn.command.kind] >= 1
        if task == "fetch":
            assert copies[drawn.command.kind] == 1

        names = list(drawn.starts)
        for i, name in enumerate(names):
            item = ITEMS[drawn.kinds[name]]
            position, _ = drawn.starts[name]
            assert rules["radius_range_m"][0] <= np.hypot(*position[:2]) <= rules["radius_range_m"][1]
            for x, y in corners(item, drawn.starts[name]):
                assert rules["area_m"]["x"][0] <= x <= rules["area_m"]["x"][1]
                assert rules["area_m"]["y"][0] <= y <= rules["area_m"]["y"][1]
                assert task != "fetch" or not zone.contains((x, y))
            for other in names[:i]:
                distance = np.linalg.norm(position - drawn.starts[other][0])
                radii = item.footprint_radius_m + ITEMS[drawn.kinds[other]].footprint_radius_m
                assert distance >= radii + rules["min_gap_m"] - 1e-9


@pytest.mark.parametrize("task", TASKS)
def test_mode_all_puts_one_of_each_on_the_bench(task):
    gap = CONFIG["scenes"]["min_gap_m"]
    zone = LAYOUT.places["hand_over_zone"]
    for seed in range(10):
        drawn = scene(task, seed, "all")
        assert drawn.kinds == {kind: kind for kind in ITEMS}
        outlines = [_outline(p[:2], yaw, ITEMS[name].size_m[:2]) for name, (p, yaw) in drawn.starts.items()]
        if task == "fetch":
            outlines.append(_outline(zone.centre_m, 0.0, zone.size_m))
        for i, outline in enumerate(outlines):
            assert all(_distance_m(outline, other) >= gap for other in outlines[:i])


@pytest.mark.parametrize("mode", MODES)
def test_grasp_points_start_in_reach(mode):
    near, far = CONFIG["scenes"]["radius_range_m"]
    for seed in range(20):
        drawn = scene("tidy", seed, mode)
        for name, (position, yaw) in drawn.starts.items():
            x, y, _ = GRASPS[drawn.kinds[name]].point_m
            c, s = math.cos(yaw), math.sin(yaw)
            assert near <= np.hypot(position[0] + c * x - s * y, position[1] + s * x + c * y) <= far


def test_distance_between_outlines():
    square = _outline(np.zeros(2), 0.0, np.array([0.2, 0.2]))
    assert _distance_m(square, _outline(np.array([0.3, 0.0]), 0.0, np.array([0.2, 0.2]))) == pytest.approx(0.1)
    diamond = _outline(np.array([0.3, 0.0]), math.pi / 4, np.array([0.2, 0.2]))
    assert _distance_m(square, diamond) == pytest.approx(0.2 - 0.1 * math.sqrt(2))
    assert _distance_m(square, _outline(np.array([0.05, 0.0]), 0.3, np.array([0.02, 0.02]))) == 0.0


def test_same_seed_gives_the_same_scene():
    first, second = scene("tidy", 5), scene("tidy", 5)
    assert first.kinds == second.kinds
    for name in first.starts:
        np.testing.assert_array_equal(first.starts[name][0], second.starts[name][0])


def test_unknown_task_is_rejected():
    with pytest.raises(ValueError, match="unknown task"):
        scene("juggle", 0)
    with pytest.raises(ValueError, match="unknown mode"):
        scene("tidy", 0, "none")


def test_full_bins_come_to_rest():
    kinds = {f"screw_{i}": "screw" for i in range(6)} | {"pcb": "pcb", "enclosure": "enclosure"}
    robot = Robot(SCENE, kinds)
    slots = {f"screw_{i}": slot for i, slot in enumerate(LAYOUT.slots("screw", "left_bin"))}
    slots |= {kind: LAYOUT.slots(kind, "right_bin")[0] for kind in ("pcb", "enclosure")}
    for name, slot in slots.items():
        robot.set_object_pose(name, *slot)
    robot.step(500)
    bench_top = robot.model.geom("bench_top").id
    contacts = robot.data.contact.geom[: robot.data.ncon]
    assert (contacts == bench_top).any(axis=1).all()  # nothing touches a wall or another object
    for name, (position, _) in slots.items():
        np.testing.assert_allclose(robot.object_pose(name)[0], position, atol=0.001)


def test_task_scene_has_the_overhead_camera(bench):
    assert mujoco.mj_name2id(bench.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam") >= 0


def draw_for(command, seed=0, task=None):
    rng = np.random.default_rng(seed)
    return sample_scene(task or command.task, LAYOUT, ITEMS, GRASPS, CONFIG["scenes"], rng, command=command)


@pytest.mark.parametrize(
    "command",
    [
        Command("fetch", "cable", "hand_over_zone"),
        Command("sort", "screw", "right_bin"),
        Command("tidy", "nut"),
        Command("tidy"),
    ],
)
def test_a_scene_can_be_drawn_for_a_command(command):
    for seed in SEEDS:
        drawn = draw_for(command, seed)
        assert drawn.command == command
        count = list(drawn.kinds.values()).count(command.kind)
        assert 3 <= len(drawn.kinds) <= 5
        if command.kind is not None:
            assert count == 1 if command.task == "fetch" else count >= 1
        assert drawn.kinds == draw_for(command, seed).kinds


def test_a_scene_for_a_wrong_command_is_not_drawn():
    with pytest.raises(ValueError):
        draw_for(Command("tidy"), task="fetch")
    with pytest.raises(ValueError):
        draw_for(Command("fetch", "bearing", "hand_over_zone"))
