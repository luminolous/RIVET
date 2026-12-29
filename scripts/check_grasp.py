"""Close the hand around each training object, lift it 10 cm, hold it and report slip.

The hand starts at the grasp pose with a small random error; approach and placing come later (M2.3).
Run from any folder:
python scripts/check_grasp.py [--headless] [--objects NAME ...] [--count 20] [--seed 0]
"""

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco.viewer
import numpy as np
import yaml

from check_ik import place_arm
from demo_trajectory import RealTimeView
from rivet.control import ArmLimits, IkSolver, plan_line
from rivet.grasping import HandController, HandState, ObjectHold, grasp_pose, load_grasps
from rivet.sim import HAND_JOINTS, Robot, load_objects, sample_start_pose

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCENE = "scenes/bench_empty.xml"
LIFT_HEIGHT_M = 0.1
HOLD_TIME_S = 2.0
CLOSE_TIMEOUT_S = 4.0
POSITION_ERROR_M = 0.003  # largest random error of the hand along x and y
ANGLE_ERROR_RAD = math.radians(5.0)
MAX_SLIP_M = 0.005


def load_config(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


class LiftTest:
    def __init__(self, item, grasp, configs):
        self.robot = Robot(SCENE, [item.name])
        self.item, self.grasp, self.configs = item, grasp, configs
        self.redrawn = 0
        self.solver = IkSolver(configs["ik"])
        limits = ArmLimits.from_config(configs["motion"]["arm_limits"])
        self.limits = limits.scaled(configs["planning"]["limit_share"])
        self.bench = self.robot.model.geom("bench_top").id
        self.object_geoms = np.flatnonzero(
            self.robot.model.geom_bodyid == self.robot.model.body(item.name).id
        )

    def hand_touches_bench(self):
        contacts = self.robot.data.contact.geom[: self.robot.data.ncon]
        on_bench = contacts[(contacts == self.bench).any(axis=1)]
        return bool((~np.isin(on_bench, self.object_geoms)).sum(axis=1).max(initial=0) > 1)

    def run(self, rng, view):
        """One lift. Returns the outcome and the measurements, or None if the window was closed.

        Start poses whose lift is out of reach are drawn again and counted in `redrawn`: reach is
        not what this script checks.
        """
        robot, grasp = self.robot, self.grasp
        robot.reset("ready")
        ready = robot.arm_positions_rad
        lift = None
        while lift is None:
            position, yaw = sample_start_pose(self.item, robot, self.configs["objects"]["placement"], rng)
            error = [*rng.uniform(-POSITION_ERROR_M, POSITION_ERROR_M, 2), 0.0]
            turn = rng.uniform(-math.pi, math.pi) if grasp.round else rng.choice([0.0, math.pi])
            angle_error = rng.uniform(-ANGLE_ERROR_RAD, ANGLE_ERROR_RAD)
            tcp, rotation = grasp_pose(grasp, position + error, yaw + angle_error, turn)
            solution = self.solver.solve_goal(tcp, rotation, ready)
            if solution is not None:
                arm = solution.arm_positions_rad
                top = tcp + [0.0, 0.0, LIFT_HEIGHT_M]
                lift = plan_line(
                    self.solver, arm, tcp, top, rotation, self.limits, **self.configs["motion"]["line"]
                )
            self.redrawn += lift is None
        robot.set_object_pose(self.item.name, position, yaw)
        place_arm(robot, arm)
        robot.set_arm_targets(arm)
        self.place_fingers(grasp.open_radius_m)
        hand = HandController(robot, self.configs["grasping"]["hand"])
        if any(self.item.name in robot.model.geom(g).name for pair in self.robot_contacts() for g in pair):
            return "touches while open", {}

        hand.close(grasp.squeeze_rad)
        bench_touch = False
        dt = robot.model.opt.timestep
        for _ in range(round(CLOSE_TIMEOUT_S / dt)):
            hand.update()
            robot.step()
            bench_touch |= self.hand_touches_bench()
            if not view.update():
                return None
            if hand.state in (HandState.HOLDING, HandState.MISSED, HandState.LOST):
                break
        shift = np.linalg.norm(robot.object_pose(self.item.name)[0][:2] - position[:2])
        if hand.state is not HandState.HOLDING:
            return hand.state.value, {"shift_m": shift}

        hold = ObjectHold(robot, self.item.name)
        slip = turned = 0.0
        for i in range(1, math.ceil((lift.duration_s + HOLD_TIME_S) / dt) + 1):
            robot.set_arm_targets(*lift.sample(i * dt)[:2])
            hand.update()
            robot.step()
            if i % 10 == 0:
                slip, turned = max(slip, hold.slip_m()), max(turned, hold.turn_rad())
            if not view.update():
                return None
        measured = {
            "shift_m": shift,
            "slip_m": slip,
            "turn_rad": turned,
            "touch_n": robot.finger_touch_n.min(),
            "bench_touch": bench_touch,
        }
        if hand.state is HandState.LOST or robot.object_pose(self.item.name)[0][2] < LIFT_HEIGHT_M / 2:
            return "dropped", measured
        return ("held" if slip < MAX_SLIP_M else "slipped"), measured

    def place_fingers(self, pad_radius_m):
        """Put the fingers in an open pose without simulating the move."""
        joints = HandController(self.robot, self.configs["grasping"]["hand"]).joint_positions(pad_radius_m)
        for name, value in zip(HAND_JOINTS, joints):
            self.robot.data.joint(name).qpos = value
        self.robot.set_hand_targets(joints)
        mujoco.mj_forward(self.robot.model, self.robot.data)

    def robot_contacts(self):
        contacts = self.robot.data.contact.geom[: self.robot.data.ncon]
        return contacts[~(contacts == self.bench).any(axis=1)]


def main():
    parser = argparse.ArgumentParser(description="Grasp and lift check")
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    parser.add_argument("--objects", nargs="+", help="default: all training objects")
    parser.add_argument("--count", type=int, help="lifts per object; default 20, or 2 with a window")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    count = args.count or (20 if args.headless else 2)

    configs = {n: load_config(f"{n}.yaml") for n in ("grasping", "ik", "motion", "objects", "planning")}
    grasps, items = load_grasps(configs["grasping"]), load_objects(configs["objects"])
    print(
        f"{'object':<16}{'held':>7}{'shift':>8}{'slip':>8}{'turn':>8}{'force':>8}{'bench':>8}\n"
        f"{'':<16}{'':>7}{'mm':>8}{'mm':>8}{'deg':>8}{'N min':>8}{'touch':>8}"
    )
    names = args.objects or [name for name, item in items.items() if not item.held_back]
    all_held = True
    for name in names:
        test = LiftTest(items[name], grasps[name], configs)
        rng = np.random.default_rng(args.seed)
        if args.headless:
            results = [test.run(rng, RealTimeView(test.robot, None)) for _ in range(count)]
        else:
            with mujoco.viewer.launch_passive(test.robot.model, test.robot.data) as viewer:
                viewer.cam.distance, viewer.cam.elevation = 0.9, -25
                results = [test.run(rng, RealTimeView(test.robot, viewer)) for _ in range(count)]
            if None in results:
                print("Window closed.")
                continue
        outcomes = Counter(outcome for outcome, _ in results)
        done = [m for _, m in results if "slip_m" in m]
        all_held &= outcomes["held"] == count
        line = f"{name:<16}{f'{outcomes['held']}/{count}':>7}"
        if done:
            line += (
                f"{1000 * max(m['shift_m'] for m in done):>8.1f}{1000 * max(m['slip_m'] for m in done):>8.2f}"
                f"{math.degrees(max(m['turn_rad'] for m in done)):>8.1f}{min(m['touch_n'] for m in done):>8.1f}"
                f"{sum(m['bench_touch'] for m in done):>8}"
            )
        failures = {k: v for k, v in outcomes.items() if k != "held"}
        notes = [f"{v} x {k}" for k, v in failures.items()]
        if test.redrawn:
            notes.append(f"{test.redrawn} start poses out of reach, drawn again")
        print(line + "".join(f"   {note}" for note in notes), flush=True)
    return 0 if all_held else 1


if __name__ == "__main__":
    sys.exit(main())
