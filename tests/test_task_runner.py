"""Whole tasks, including failures that are caused on purpose, and the judge."""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from rivet.control import ArmLimits, IkSolver
from rivet.grasping import ArmMover, load_grasps
from rivet.planning import PathPlanner
from rivet.sim import Robot, load_objects
from rivet.tasks import Command, ContactMonitor, TaskRunner, find_problems, load_layout, read_poses

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = {
    name: yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    for name in ("grasping", "ik", "motion", "objects", "planning", "tasks")
}
LAYOUT = load_layout(CONFIGS["tasks"])
ITEMS = load_objects(CONFIGS["objects"])
GRASPS = load_grasps(CONFIGS["grasping"])
SCENE = "scenes/bench_tasks.xml"
SORT = Command("sort", "screw", "left_bin")


class Bench:
    """Runs a task. `disturb(bench)` is called after every physics step and may move objects."""

    def __init__(self, kinds, starts, disturb=lambda bench: None):
        self.kinds = kinds
        self.robot = Robot(SCENE, kinds)
        for name, (x, y, yaw) in starts.items():
            self.robot.set_object_pose(name, [x, y, 0.0], yaw)
        limits = ArmLimits.from_config(CONFIGS["motion"]["arm_limits"])
        self.monitor = ContactMonitor(self.robot, limits.speed_rad_s)
        self.disturb = disturb
        planner = PathPlanner(self.robot, CONFIGS["planning"])
        self.mover = ArmMover(
            self.robot, IkSolver(CONFIGS["ik"]), planner, limits, CONFIGS, self.on_step
        )
        self.runner = TaskRunner(self.mover, LAYOUT, GRASPS, CONFIGS)
        self.robot.step(100)
        self.before = read_poses(self.robot)

    def on_step(self):
        self.monitor.update(self.runner.moving)
        self.disturb(self)
        return True

    def run(self, command):
        result = self.runner.run(command, self.kinds, np.random.default_rng(0))
        self.robot.step(300)
        return result

    def problems(self, command):
        after = read_poses(self.robot)
        return find_problems(command, LAYOUT, ITEMS, self.kinds, self.before, after, CONFIGS["tasks"])


def test_sort_moves_all_copies_and_nothing_else():
    kinds = {"screw_1": "screw", "screw_2": "screw", "glass_vial": "glass_vial"}
    starts = {"screw_1": (0.1, 0.4, 0.5), "screw_2": (-0.1, 0.45, 2.0), "glass_vial": (0.0, 0.35, 0.0)}
    bench = Bench(kinds, starts)
    result = bench.run(SORT)
    assert result.finished, result.reason
    assert len(result.moves) == 2 and result.repeats == 0
    assert bench.problems(SORT) == []
    assert not bench.monitor.collisions
    assert bench.monitor.speed_ratio < 1.0


def move_screw_when(condition, spots):
    """Each time `condition(bench)` becomes true, move the screw to the next of `spots`."""
    left, was = list(spots), False

    def disturb(bench):
        nonlocal was
        now = condition(bench)
        if now and not was and left:
            bench.robot.set_object_pose("screw", left.pop(0))
        was = now

    return disturb


def is_closing(bench):
    return bench.mover.hand.state.value == "closing"


def is_carried(bench):
    return bench.robot.object_pose("screw")[0][2] > 0.08


@pytest.mark.parametrize(
    "condition, reason", [(is_closing, "missed grasp"), (is_carried, "dropped")]
)
def test_failed_grasp_is_repeated_once(condition, reason):
    disturb = move_screw_when(condition, [[-0.1, 0.45, 0.0]])
    bench = Bench({"screw": "screw"}, {"screw": (0.1, 0.4, 0.0)}, disturb)
    result = bench.run(SORT)
    assert [move.reason for move in result.moves] == [reason, "placed"]
    assert result.finished and result.repeats == 1
    assert bench.problems(SORT) == []


def test_runner_gives_up_after_the_second_failure():
    # The second time, the screw is moved from its new place back to the first one.
    disturb = move_screw_when(is_closing, [[-0.1, 0.45, 0.0], [0.1, 0.4, 0.0]])
    bench = Bench({"screw": "screw"}, {"screw": (0.1, 0.4, 0.0)}, disturb)
    result = bench.run(SORT)
    assert [move.reason for move in result.moves] == ["missed grasp"] * 2
    assert not result.finished and "missed grasp" in result.reason
    assert bench.problems(SORT) == ["screw is not in left_bin"]


def test_failed_object_waits_for_the_others():
    """The nearest object fails once. It must come again last, when there is more room."""
    disturb = move_screw_when(is_closing, [[-0.1, 0.45, 0.0]])
    kinds = {"screw": "screw", "nut": "nut", "glass_vial": "glass_vial"}
    starts = {"screw": (0.0, 0.42, 0.0), "nut": (0.15, 0.35, 0.0), "glass_vial": (-0.15, 0.32, 0.0)}
    result = Bench(kinds, starts, disturb).run(Command("tidy"))
    assert result.finished, result.reason
    assert [move.name for move in result.moves][0] == [move.name for move in result.moves][-1] == "screw"
    assert result.repeats == 1


def test_object_between_neighbours_is_reported_as_blocked():
    kinds = {"glass_vial": "glass_vial", **{f"screw_{i}": "screw" for i in range(4)}}
    starts = {"glass_vial": (0.0, 0.42, 0.0)}
    for i in range(4):
        angle = i * math.pi / 2
        starts[f"screw_{i}"] = (0.035 * math.cos(angle), 0.42 + 0.035 * math.sin(angle), angle + math.pi / 2)
    bench = Bench(kinds, starts)
    ready = bench.robot.arm_positions_rad
    result = bench.run(Command("fetch", "glass_vial", "hand_over_zone"))
    assert not result.finished and result.reason == "no way to move glass_vial"
    assert result.moves == []
    np.testing.assert_allclose(bench.robot.arm_positions_rad, ready, atol=1e-3)


def judged(command, kinds, change):
    """Problems after a perfect task that was then changed by hand."""
    robot = Robot(SCENE, kinds)
    for i, name in enumerate(kinds):
        robot.set_object_pose(name, [-0.2 + 0.2 * i, 0.4, 0.0])
    before = read_poses(robot)
    for name, kind in kinds.items():
        if command.kind in (None, kind):
            robot.set_object_pose(name, *LAYOUT.slots(kind, command.place or LAYOUT.homes[kind])[0])
    change(robot)
    return find_problems(command, LAYOUT, ITEMS, kinds, before, read_poses(robot), CONFIGS["tasks"])


def turn(robot, name, axis, degrees):
    half = math.radians(degrees) / 2
    robot.data.joint(f"{name}_free").qpos[3:] = [math.cos(half), *(math.sin(half) * np.array(axis))]
    mujoco.mj_forward(robot.model, robot.data)


def test_judge():
    kinds = {"screw": "screw", "glass_vial": "glass_vial"}
    assert judged(SORT, kinds, lambda r: None) == []
    assert judged(SORT, kinds, lambda r: r.set_object_pose("screw", [0.0, 0.5, 0.0])) == ["screw is not in left_bin"]
    assert judged(SORT, kinds, lambda r: r.set_object_pose("glass_vial", [0.01, 0.4, 0.0])) == [
        "glass_vial was moved, but not named"
    ]
    assert judged(SORT, kinds, lambda r: turn(r, "glass_vial", [1, 0, 0], 90)) == ["glass_vial tipped over"]
    assert judged(SORT, kinds, lambda r: r.set_object_pose("screw", [0.42, 0.04, 0.03])) == [
        "screw does not lie on the bench"
    ]
    assert judged(Command("tidy"), kinds, lambda r: None) == []
    # Partly over the edge of the bin counts as outside.
    edge = judged(SORT, kinds, lambda r: r.set_object_pose("screw", [0.42 + 0.10, 0.04, 0.0]))
    assert edge == ["screw is not in left_bin"]


def test_screwdriver_may_roll_but_not_stand():
    kinds, fetch = {"screwdriver": "screwdriver"}, Command("fetch", "screwdriver", "hand_over_zone")

    def roll(robot):
        # Rolled by 40 deg on the spot: the origin swings around the middle of the handle.
        angle, radius = math.radians(40), 0.0125
        turn(robot, "screwdriver", [1, 0, 0], 40)
        robot.data.joint("screwdriver_free").qpos[1:3] += [radius * math.sin(angle), radius * (1 - math.cos(angle))]
        turn(robot, "screwdriver", [1, 0, 0], 40)

    assert judged(fetch, kinds, roll) == []
    assert judged(fetch, kinds, lambda r: turn(r, "screwdriver", [0, 1, 0], 60)) == ["screwdriver tipped over"]


def test_monitor_reports_contacts_that_are_not_allowed():
    robot = Robot(SCENE, ["enclosure", "nut"])
    monitor = ContactMonitor(robot, np.ones(7))
    robot.set_object_pose("enclosure", [0.0, 0.5, 0.0])
    robot.set_object_pose("nut", [0.0, 0.5, 0.0395])
    robot.step()
    monitor.update(None)
    assert not monitor.collisions  # objects may touch each other while nobody moves them
    monitor.update("nut")
    assert monitor.collisions == {"enclosure_case and nut_body"}
    monitor.collisions.clear()
    hand, _ = robot.site_pose("grasp_tcp")
    robot.set_object_pose("nut", hand)
    robot.set_object_pose("enclosure", hand)
    robot.step()
    monitor.update("enclosure")
    assert any("finger" in c or "nut" in c for c in monitor.collisions)


def test_hand_stays_upright_while_it_carries():
    """In this case the arm solution for the shelf side used to flip the wrist over on the way."""
    tilt = 0.0

    def watch(bench):
        nonlocal tilt
        if bench.robot.object_pose("hex_key")[0][2] > 0.03:
            _, rotation = bench.robot.site_pose("grasp_tcp")
            tilt = max(tilt, math.acos(min(1.0, -rotation[2, 2])))

    bench = Bench({"hex_key": "hex_key"}, {"hex_key": (0.161, 0.5323, -1.8016)}, watch)
    command = Command("tidy")
    assert bench.run(command).finished
    assert bench.problems(command) == []
    assert 0.0 < tilt < CONFIGS["planning"]["max_carry_tilt_rad"] + math.radians(2)


@pytest.mark.parametrize("kind", CONFIGS["tasks"]["judge"]["round"])
def test_round_objects_are_circles_in_their_models(kind):
    robot = Robot(SCENE, [kind])
    model, data = robot.model, robot.data
    robot.set_object_pose(kind, [0.0, 0.4, 0.0], 0.0)
    mujoco.mj_forward(model, data)
    reach = 0.0
    for geom in np.flatnonzero(model.geom_bodyid == model.body(kind).id):
        if not model.geom_contype[geom]:
            continue
        axis, size = data.geom_xmat[geom].reshape(3, 3)[:, 2], model.geom_size[geom]
        centre = data.geom_xpos[geom] - robot.object_pose(kind)[0]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            ends = [centre + side * size[1] * axis for side in (-1, 1)]
        else:
            assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER and axis[2] > 0.999
            ends = [centre]
        reach = max(reach, *(np.hypot(*end[:2]) + size[0] for end in ends))
    assert reach == pytest.approx(ITEMS[kind].size_m[:2].max() / 2, abs=1e-4)


@pytest.mark.parametrize("kind", CONFIGS["tasks"]["judge"]["round"])
def test_turn_of_a_round_object_does_not_matter(kind):
    shelf, radius = LAYOUT.places["shelf"], ITEMS[kind].size_m[0] / 2
    y = shelf.centre_m[1]
    edge = shelf.centre_m[0] - shelf.size_m[0] / 2 + radius
    for yaw in np.radians([0, 20, 45]):
        inside = judged(Command("tidy"), {kind: kind}, lambda r: r.set_object_pose(kind, [edge + 0.002, y, 0.0], yaw))
        outside = judged(Command("tidy"), {kind: kind}, lambda r: r.set_object_pose(kind, [edge - 0.002, y, 0.0], yaw))
        assert inside == [] and outside == [f"{kind} is not in shelf"]


def test_other_objects_are_measured_by_their_corners():
    rack = LAYOUT.places["tool_rack"]
    middle = [rack.centre_m[0], rack.centre_m[1] + rack.size_m[1] / 2 - 0.03, 0.0]
    kinds = {"pliers": "pliers"}
    assert judged(Command("tidy"), kinds, lambda r: r.set_object_pose("pliers", middle, 0.0)) == []
    turned = judged(Command("tidy"), kinds, lambda r: r.set_object_pose("pliers", middle, math.pi / 4))
    assert turned == ["pliers is not in tool_rack"]
