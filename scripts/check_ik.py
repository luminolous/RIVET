"""Solve inverse kinematics for random straight-down targets on the bench. Collisions are not checked.

Run from any folder:  python scripts/check_ik.py [--count 200] [--seed 0]
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from rivet.control import IkSolver, downward_rotation
from rivet.sim import ARM_JOINTS, Robot

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ik.yaml"
RADIUS_RANGE_M = (0.28, 0.58)  # placement band around the base axis
BENCH_BACK_EDGE_Y_M = -0.07    # the band stays inside the other three edges
TARGET_HEIGHT_M = 0.015
REQUIRED_SUCCESS_RATE = 0.95


def sample_target(rng):
    """Position spread evenly over the band, and a random roll angle."""
    while True:
        radius = math.sqrt(rng.uniform(RADIUS_RANGE_M[0] ** 2, RADIUS_RANGE_M[1] ** 2))
        angle = rng.uniform(-math.pi, math.pi)
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        if y >= BENCH_BACK_EDGE_Y_M:
            return np.array([x, y, TARGET_HEIGHT_M]), rng.uniform(-math.pi, math.pi)


def main():
    parser = argparse.ArgumentParser(description="Inverse kinematics check")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    solver = IkSolver(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    ready = Robot("rivet.xml").arm_positions_rad
    rng = np.random.default_rng(args.seed)

    solutions, times_s = [], []
    for _ in range(args.count):
        position, roll = sample_target(rng)
        begin = time.perf_counter()
        solution = solver.solve(position, downward_rotation(roll), ready)
        times_s.append(time.perf_counter() - begin)
        if solution is None:
            print(f"FAILED  x={position[0]:+.3f} y={position[1]:+.3f} m, roll={math.degrees(roll):+.1f} deg")
        else:
            solutions.append(solution)

    rate = len(solutions) / args.count
    print(f"solved                  {len(solutions)}/{args.count} ({100 * rate:.1f}%), seed {args.seed}")
    print(f"time per target         mean {1000 * np.mean(times_s):.1f} ms, max {1000 * max(times_s):.1f} ms")
    if solutions:
        change = np.degrees(np.abs([s.arm_positions_rad - ready for s in solutions]))
        attempts = np.bincount([s.attempts for s in solutions])[1:]
        print(f"largest position error  {1000 * max(s.position_error_m for s in solutions):.4f} mm")
        print(f"largest angle error     {math.degrees(max(s.orientation_error_rad for s in solutions)):.4f} deg")
        print(f"solved on attempt       {', '.join(f'{n}: {c}' for n, c in enumerate(attempts, start=1))}")
        print("largest change from ready")
        for name, value in zip(ARM_JOINTS, change.max(axis=0)):
            print(f"  {name:<22}{value:.1f} deg")
    return 0 if rate >= REQUIRED_SUCCESS_RATE else 1


if __name__ == "__main__":
    sys.exit(main())
