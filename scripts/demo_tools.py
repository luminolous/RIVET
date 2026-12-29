"""Take each tool from the dock, carry it to a random place, return it, and repeat.

The cycles of one run follow each other without putting the tools back in place, so errors that
add up become visible. Run from any folder:
python scripts/demo_tools.py [--headless] [--tools tool_suction tool_magnet] [--count 50] [--seed 0]
"""

import argparse
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco.viewer
import numpy as np
import yaml

from check_ik import sample_target
from demo_trajectory import RealTimeView
from rivet.control import ArmLimits, IkSolver, downward_rotation
from rivet.grasping import ArmMover, Stopped, ToolChanger
from rivet.grasping.arm_mover import MotionFailed
from rivet.planning import PathPlanner
from rivet.sim import Robot

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCENE = "scenes/bench.xml"
TOOLS = ("tool_suction", "tool_magnet")
CARRY_HEIGHT_M = 0.2       # height of grasp_tcp at the random places
REST_TIME_S = 0.5          # pause after each cycle, before the docked tool is measured
REQUIRED_SUCCESS_RATE = 0.98


def load_config(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


class ToolCycles:
    """Runs cycles with one tool and measures them from outside the controller."""

    def __init__(self, tool):
        configs = {n: load_config(n) for n in ("grasping", "ik", "motion", "planning")}
        self.tool = tool
        self.robot = Robot(SCENE)
        self.ready = self.robot.arm_positions_rad
        self.view = RealTimeView(self.robot, None)
        self.limits = ArmLimits.from_config(configs["motion"]["arm_limits"])
        planner = PathPlanner(self.robot, configs["planning"])
        self.mover = ArmMover(
            self.robot, IkSolver(configs["ik"]), planner, self.limits, configs, self.watch
        )
        self.changer = ToolChanger(self.mover, configs["grasping"]["tools"])
        model = self.robot.model
        bodies = [model.body(b).name for b in model.geom_bodyid]
        self.is_finger = np.array([b.startswith("finger_") for b in bodies])
        self.is_tool = np.array([b == tool for b in bodies])
        self.is_dock = np.array([b == "tool_dock" for b in bodies])
        self.is_other_tool = np.array([b in TOOLS and b != tool for b in bodies])

    def watch(self):
        """Called after every physics step."""
        model, data = self.robot.model, self.robot.data
        geoms = data.contact.geom[: data.ncon]
        if len(geoms):
            in_use = self.is_tool[geoms].any(axis=1) & (self.is_finger | self.is_dock)[geoms].any(axis=1)
            docked = self.is_other_tool[geoms].any(axis=1) & self.is_dock[geoms].any(axis=1)
            for pair in geoms[~(in_use | docked)]:
                self.collisions.add(" and ".join(model.body(model.geom_bodyid[g]).name for g in pair))
        self.speed_ratio = max(
            self.speed_ratio, (np.abs(self.robot.arm_speeds_rad_s) / self.limits.speed_rad_s).max()
        )
        if self.robot.tool_is_locked(self.tool):
            mount, _ = self.robot.site_pose("tool_mount")
            origin, _ = self.robot.site_pose(f"{self.tool}_origin")
            self.play = max(self.play, np.linalg.norm(origin - mount))
        return self.view.update()

    def random_place(self, rng):
        """A free arm pose above the bench, with the tool in the hand."""
        while True:
            position, roll = sample_target(rng)
            position[2] = CARRY_HEIGHT_M
            solution = self.mover.solver.solve_goal(position, downward_rotation(roll), self.mover.arm_rad)
            if solution is not None and self.mover.planner.checker.is_free(solution.arm_positions_rad):
                return solution.arm_positions_rad

    def run(self, rng):
        self.collisions, self.speed_ratio, self.play = set(), 0.0, 0.0
        cycle = {"offset_m": 0.0, "angle_rad": 0.0}
        try:
            self.mover.move_free(self.ready, self.mover.free_limits, rng)
            picked = self.changer.pick_up(self.tool, rng)
            cycle |= {"offset_m": picked.offset_m, "angle_rad": picked.angle_rad}
            outcome = picked.reason
            if picked.success:
                self.mover.move_free(self.random_place(rng), self.mover.carry_limits, rng)
                outcome = self.changer.return_tool(rng).reason
            for _ in range(round(REST_TIME_S / self.robot.model.opt.timestep)):
                self.mover.step()
        except MotionFailed as failure:
            outcome = str(failure)
        slot, slot_rotation = self.robot.site_pose(f"{self.tool}_slot")
        position, rotation = self.robot.object_pose(self.tool)
        tilt = math.acos(np.clip(rotation[:, 2] @ slot_rotation[:, 2], -1.0, 1.0))
        turn = math.acos(np.clip((np.trace(rotation.T @ slot_rotation) - 1) / 2, -1.0, 1.0))
        if outcome == "returned" and self.collisions:
            outcome = "collision"
        elif outcome == "returned" and self.speed_ratio > 1.0:
            outcome = "too fast"
        return cycle | {
            "outcome": outcome,
            "collisions": self.collisions,
            "speed_ratio": self.speed_ratio,
            "play_m": self.play,
            "docked_m": np.linalg.norm(position - slot),
            "tilt_rad": tilt,
            "turn_rad": turn,
        }


def run_cycles(tool, count, seed):
    cycles, rng = ToolCycles(tool), np.random.default_rng(seed)
    return [cycles.run(rng) for _ in range(count)]


def report(tool, results):
    returned = sum(r["outcome"] == "returned" for r in results)
    worst = {k: max(r[k] for r in results) for k in results[0] if k not in ("outcome", "collisions")}
    print(
        f"{tool:<14}{f'{returned}/{len(results)}':>8}  before locking: {1000 * worst['offset_m']:.2f} mm, "
        f"{math.degrees(worst['angle_rad']):.2f} deg; play while locked: {1000 * worst['play_m']:.2f} mm\n"
        f"{'':<24}back in the dock: {1000 * worst['docked_m']:.2f} mm, tilt {math.degrees(worst['tilt_rad']):.2f} deg, "
        f"turn {math.degrees(worst['turn_rad']):.2f} deg; speed {100 * worst['speed_ratio']:.1f}% of the limits"
    )
    for outcome, count in Counter(r["outcome"] for r in results if r["outcome"] != "returned").items():
        numbers = [i for i, r in enumerate(results, start=1) if r["outcome"] == outcome]
        touched = sorted({c for r in results if r["outcome"] == outcome for c in r["collisions"]})
        print(f"    {count} x {outcome}, cycles {numbers}" + (f": {', '.join(touched)}" if touched else ""))
    return returned >= REQUIRED_SUCCESS_RATE * len(results)


def main():
    parser = argparse.ArgumentParser(description="Tool pick-up and return demo")
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    parser.add_argument("--tools", nargs="+", choices=TOOLS, default=TOOLS)
    parser.add_argument("--count", type=int, help="cycles per tool; default 50, or 1 with a window")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    count = args.count or (50 if args.headless else 1)

    if args.headless:
        with ProcessPoolExecutor(len(args.tools)) as pool:
            jobs = [pool.submit(run_cycles, tool, count, args.seed) for tool in args.tools]
            passed = [report(tool, job.result()) for tool, job in zip(args.tools, jobs)]
        return 0 if all(passed) else 1
    for tool in args.tools:
        cycles = ToolCycles(tool)
        with mujoco.viewer.launch_passive(cycles.robot.model, cycles.robot.data) as viewer:
            cycles.view = RealTimeView(cycles.robot, viewer)
            rng = np.random.default_rng(args.seed)
            try:
                report(tool, [cycles.run(rng) for _ in range(count)])
            except Stopped:
                print(f"{tool:<14}window closed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
