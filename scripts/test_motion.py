"""M1 acceptance test: reach random straight-down targets from `ready` and report the motion.

Each target is a planned move to a hover pose 100 mm above it, then a straight line down.
Failed targets stay in the count. Run from any folder:
python scripts/test_motion.py [--count 200] [--seed 0] [--jobs 8]
"""

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from check_ik import sample_target
from demo_line import (
    LINE_LENGTH_M,
    MAX_ANGLE_ERROR_RAD,
    MAX_POSITION_ERROR_M,
    REQUIRED_SUCCESS_RATE,
    SCENE,
    execute,
    load_config,
)
from demo_trajectory import RealTimeView
from rivet.control import ArmLimits, IkSolver, PathTrajectory, downward_rotation, plan_line
from rivet.planning import PathPlanner
from rivet.sim import Robot

_tester = None  # one per worker process


class MotionTester:
    def __init__(self):
        self.robot = Robot(SCENE)
        self.view = RealTimeView(self.robot, None)
        self.solver = IkSolver(load_config("ik.yaml"))
        motion = load_config("motion.yaml")
        self.line_config = motion["line"]
        self.limits = ArmLimits.from_config(motion["arm_limits"])
        self.planning = load_config("planning.yaml")
        self.planned_limits = self.limits.scaled(self.planning["limit_share"])
        self.planner = PathPlanner(self.robot, self.planning)

    def run(self, target, roll, rng):
        """Reach one target from `ready`. Returns the measured motion, or the reason it failed."""
        self.robot.reset("ready")
        ready = self.robot.arm_positions_rad
        rotation = downward_rotation(roll)
        hover = target + [0.0, 0.0, LINE_LENGTH_M]
        solution = self.solver.solve_goal(hover, rotation, ready)
        if solution is None:
            return "hover pose out of reach"
        above = solution.arm_positions_rad
        line = plan_line(
            self.solver, above, hover, target, rotation, self.planned_limits, **self.line_config
        )
        if line is None:
            return "line out of reach"
        plan = self.planner.plan(ready, above, rng)
        if plan is None:
            return "no collision-free path"
        move = PathTrajectory(plan.path, self.planned_limits, self.planning["smoothing_time_s"])
        return {
            "move": execute(self.robot, move, self.limits, self.view),
            "line": execute(self.robot, line, self.limits, self.view, (hover, target, rotation)),
        }


def start_worker():
    global _tester
    _tester = MotionTester()


def run_target(job):
    index, seed, target, roll = job
    # A generator per target keeps the result independent of the number of processes.
    return _tester.run(target, roll, np.random.default_rng([seed, index]))


def report(jobs, results):
    """Print the results. Returns True if all M1 criteria are met."""
    total = len(results)
    reached, in_contact = [], 0
    for (index, _, target, roll), result in zip(jobs, results):
        reason = result if isinstance(result, str) else None
        if reason is None and result["move"]["contact_steps"] + result["line"]["contact_steps"]:
            reason = "contact"
            in_contact += 1
        if reason is not None:
            print(
                f"FAILED  target {index} (x={target[0]:+.3f} y={target[1]:+.3f} m, "
                f"roll={math.degrees(roll):+.1f} deg): {reason}"
            )
        else:
            reached.append(result)
    moved = [r for r in results if not isinstance(r, str)]
    print(f"targets {total}, moved to {len(moved)}, with contact {in_contact}")
    if not moved:
        return False

    # Accuracy, speed and jerk cover every target the arm moved to, also those with contact.
    lines = [r["line"] for r in moved]
    parts = lines + [r["move"] for r in moved]
    final_mm = 1000 * np.array([line["final_error_m"] for line in lines])
    final_deg = np.degrees([line["final_angle_rad"] for line in lines])
    off_line_mm = 1000 * np.array([line["off_line_m"] for line in lines])
    speed = max(p["speed_ratio"] for p in parts)
    checks = (
        (
            len(reached) >= REQUIRED_SUCCESS_RATE * total,
            f"reached without collision   {len(reached)}/{total} ({100 * len(reached) / total:.1f}%)",
        ),
        (
            final_mm.max() <= 1000 * MAX_POSITION_ERROR_M
            and final_deg.max() <= math.degrees(MAX_ANGLE_ERROR_RAD),
            f"final hand error            {final_mm.max():.3f} mm and {final_deg.max():.4f} deg",
        ),
        (speed <= 1.0, f"joint speed                 {100 * speed:.1f}% of the design limits"),
        (
            off_line_mm.max() <= 1000 * MAX_POSITION_ERROR_M,
            f"distance from the line      {off_line_mm.max():.3f} mm",
        ),
    )
    for passed, text in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {text}")
    durations = np.array([r["move"]["duration_s"] + r["line"]["duration_s"] for r in moved])
    jerks = np.array([max(r["move"]["jerk_rad_s3"], r["line"]["jerk_rad_s3"]) for r in moved])
    print(f"      largest joint jerk          {jerks.max():.1f} rad/s^3 (median target {np.median(jerks):.1f})")
    acceleration = max(p["acceleration_ratio"] for p in parts)
    print(f"      joint acceleration          {100 * acceleration:.1f}% of the estimated limits")
    print(f"      motion time per target      mean {durations.mean():.2f} s, max {durations.max():.2f} s")
    return all(passed for passed, _ in checks)


def main():
    parser = argparse.ArgumentParser(description="M1 acceptance test")
    parser.add_argument("--count", type=int, default=200, help="number of targets")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    jobs = [(i, args.seed, *sample_target(rng)) for i in range(1, args.count + 1)]
    with ProcessPoolExecutor(args.jobs, initializer=start_worker) as pool:
        results = list(pool.map(run_target, jobs))
    return 0 if report(jobs, results) else 1


if __name__ == "__main__":
    sys.exit(main())
