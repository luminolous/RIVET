"""Solve inverse kinematics for random straight-down targets on the bench.

Contacts are counted at the solved poses only, with the fingers as in `ready`.
Run from any folder:  python scripts/check_ik.py [--count 200] [--seeds 0 1 2]
"""

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml

from rivet.control import IkSolver, downward_rotation
from rivet.sim import ARM_JOINTS, Robot

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ik.yaml"
RADIUS_RANGE_M = (0.28, 0.58)  # placement band around the base axis
BENCH_BACK_EDGE_Y_M = -0.07    # the band stays inside the other three edges
TARGET_HEIGHT_M = 0.025        # the fingertips touch the bench below 0.0195 m in the `ready` finger pose
REQUIRED_SUCCESS_RATE = 0.95


def sample_target(rng):
    """Position spread evenly over the band, and a random roll angle."""
    while True:
        radius = math.sqrt(rng.uniform(RADIUS_RANGE_M[0] ** 2, RADIUS_RANGE_M[1] ** 2))
        angle = rng.uniform(-math.pi, math.pi)
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        if y >= BENCH_BACK_EDGE_Y_M:
            return np.array([x, y, TARGET_HEIGHT_M]), rng.uniform(-math.pi, math.pi)


def place_arm(robot, arm_positions_rad):
    """Put the arm in a pose without simulating the move."""
    for name, value in zip(ARM_JOINTS, arm_positions_rad):
        robot.data.joint(name).qpos = value
    mujoco.mj_forward(robot.model, robot.data)


def main():
    parser = argparse.ArgumentParser(description="Inverse kinematics check")
    parser.add_argument("--count", type=int, default=200, help="targets per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    solver = IkSolver(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    robot = Robot("scenes/bench_empty.xml")
    ready = robot.arm_positions_rad

    solutions, times_s, elbow_heights_m = [], [], []
    in_contact = 0
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        for _ in range(args.count):
            position, roll = sample_target(rng)
            label = f"x={position[0]:+.3f} y={position[1]:+.3f} m, roll={math.degrees(roll):+.1f} deg"
            begin = time.perf_counter()
            solution = solver.solve_goal(position, downward_rotation(roll), ready)
            times_s.append(time.perf_counter() - begin)
            if solution is None:
                print(f"FAILED  {label}")
                continue
            if not solution.elbow_preferred:
                print(f"ELBOW   {label}, {math.degrees(solution.elbow_deviation_rad):.1f} deg off")
            solutions.append(solution)
            place_arm(robot, solution.arm_positions_rad)
            # The elbow axis is the origin of the forearm, and the bench top is at height zero.
            elbow_heights_m.append(robot.data.body("forearm").xpos[2])
            in_contact += robot.data.ncon > 0

    total = args.count * len(args.seeds)
    rate = len(solutions) / total
    print(f"solved                  {len(solutions)}/{total} ({100 * rate:.1f}%), seeds {args.seeds}")
    print(f"time per target         mean {1000 * np.mean(times_s):.1f} ms, max {1000 * max(times_s):.1f} ms")
    if solutions:
        change = np.degrees(np.abs([s.arm_positions_rad - ready for s in solutions]))
        attempts = np.bincount([s.attempts for s in solutions])[1:]
        print(f"largest position error  {1000 * max(s.position_error_m for s in solutions):.4f} mm")
        print(f"largest angle error     {math.degrees(max(s.orientation_error_rad for s in solutions)):.4f} deg")
        print(f"starting poses tried    {', '.join(f'{n}: {c}' for n, c in enumerate(attempts, start=1))}")
        print(f"elbow not preferred     {sum(not s.elbow_preferred for s in solutions)}")
        print(f"lowest elbow axis       {1000 * min(elbow_heights_m):.0f} mm above the bench")
        print(f"poses in contact        {in_contact}")
        print("largest change from ready")
        for name, value in zip(ARM_JOINTS, change.max(axis=0)):
            print(f"  {name:<22}{value:.1f} deg")
    return 0 if rate >= REQUIRED_SUCCESS_RATE else 1


if __name__ == "__main__":
    sys.exit(main())
