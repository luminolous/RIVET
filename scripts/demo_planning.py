"""Move the arm between random hover poses around an obstacle and report planning and motion.

The hover poses are 100 mm above the M1 targets; the last part down is a straight approach (M1.5).
Run from any folder:  python scripts/demo_planning.py [--headless] [--count 10] [--seed 0]
"""

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np
import yaml

from check_ik import TARGET_HEIGHT_M, place_arm, sample_target
from demo_trajectory import RealTimeView
from rivet.control import ArmLimits, IkSolver, PathTrajectory, downward_rotation
from rivet.planning import CollisionChecker, PathPlanner
from rivet.sim import Robot

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCENE = "scenes/bench_obstacle.xml"
HOVER_HEIGHT_M = TARGET_HEIGHT_M + 0.1
SETTLE_TIME_S = 0.3
DISTANCE_RANGE_M = 0.05  # gaps wider than this are not measured
DISTANCE_EVERY = 5       # physics steps between two gap measurements
REQUIRED_SUCCESS_RATE = 0.95


def load_config(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def sample_goals(count, rng, solver, checker, start):
    """Free arm poses above random targets. Also returns how many targets were blocked."""
    goals, blocked = [], 0
    while len(goals) < count:
        position, roll = sample_target(rng)
        position[2] = HOVER_HEIGHT_M
        solution = solver.solve_goal(position, downward_rotation(roll), start)
        if solution is not None and checker.is_free(solution.arm_positions_rad):
            goals.append(solution.arm_positions_rad)
        else:
            blocked += 1
    return goals, blocked


def execute(robot, trajectory, limits, gauge, view):
    """Follow a trajectory. Returns the measured motion, or None if the window was closed."""
    dt = robot.model.opt.timestep
    speeds = [robot.arm_speeds_rad_s]
    contact_steps, gap = 0, np.inf
    for i in range(1, math.ceil((trajectory.duration_s + SETTLE_TIME_S) / dt) + 1):
        position, speed, _ = trajectory.sample(i * dt)
        robot.set_arm_targets(position, speed)
        robot.step()
        speeds.append(robot.arm_speeds_rad_s)
        contact_steps += robot.data.ncon > 0
        if i % DISTANCE_EVERY == 0:
            gap = min(gap, gauge.nearest_distance_m(robot.arm_positions_rad))
        if not view.update():
            return None
    speeds = np.array(speeds)
    return {
        "duration_s": trajectory.duration_s,
        "contact_steps": contact_steps,
        "gap_m": gap,
        "speed_ratio": (np.abs(speeds) / limits.speed_rad_s).max(),
        "acceleration_ratio": (np.abs(np.diff(speeds, axis=0)) / dt / limits.acceleration_rad_s2).max(),
        "jerk_rad_s3": np.abs(np.diff(speeds, n=2, axis=0)).max() / dt**2,
        "final_error_rad": np.abs(robot.arm_targets_rad - robot.arm_positions_rad).max(),
    }


def run(robot, planner, gauge, goals, rng, limits, config, view):
    """Plan and execute the moves one after another. Returns the results per move."""
    moves = []
    for i, (start, goal) in enumerate(zip(goals, goals[1:]), start=1):
        begin = time.perf_counter()
        plan = planner.plan(start, goal, rng)
        plan_time_s = time.perf_counter() - begin
        if plan is None:
            print(f"move {i}: no path found after {plan_time_s:.2f} s")
            moves.append(None)
            place_arm(robot, goal)
            robot.set_arm_targets(goal)
            continue
        trajectory = PathTrajectory(plan.path, limits.scaled(config["limit_share"]), config["smoothing_time_s"])
        plan_time_s = time.perf_counter() - begin
        motion = execute(robot, trajectory, limits, gauge, view)
        if motion is None:
            print("Window closed before the demo finished.")
            return moves
        moves.append({"direct": plan.direct, "plan_time_s": plan_time_s, **motion})
        if view.viewer is not None or motion["contact_steps"]:
            print(
                f"move {i}: {'direct' if plan.direct else 'around the obstacle'}, "
                f"planned in {1000 * plan_time_s:.0f} ms, {motion['duration_s']:.2f} s, "
                f"nearest gap {1000 * motion['gap_m']:.1f} mm, contact steps {motion['contact_steps']}"
            )
    return moves


def report(moves, blocked):
    done = [m for m in moves if m is not None]
    searched = [m for m in done if not m["direct"]]
    print(f"targets skipped because the hover pose was blocked: {blocked}")
    print(f"planned           {len(done)}/{len(moves)}, of which {len(searched)} around the obstacle")
    print(f"without contact   {sum(m['contact_steps'] == 0 for m in done)}/{len(moves)}")
    for label, group in (("direct", [m for m in done if m["direct"]]), ("around", searched)):
        if not group:
            continue
        values = {key: np.array([m[key] for m in group]) for key in group[0]}
        print(
            f"{label:<10}plan time mean {1000 * values['plan_time_s'].mean():.0f} ms, "
            f"max {1000 * values['plan_time_s'].max():.0f} ms; "
            f"move time mean {values['duration_s'].mean():.2f} s, max {values['duration_s'].max():.2f} s\n"
            f"{'':<10}smallest gap {1000 * values['gap_m'].min():.1f} mm; "
            f"speed {100 * values['speed_ratio'].max():.1f}% and "
            f"acceleration {100 * values['acceleration_ratio'].max():.1f}% of the limits; "
            f"jerk {values['jerk_rad_s3'].max():.1f} rad/s^3; "
            f"final error {math.degrees(values['final_error_rad'].max()):.3f} deg"
        )
    return sum(m["contact_steps"] == 0 for m in done) >= REQUIRED_SUCCESS_RATE * len(moves)


def main():
    parser = argparse.ArgumentParser(description="Collision-free planning demo")
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    parser.add_argument("--count", type=int, default=10, help="number of moves")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    robot = Robot(SCENE)
    ready = robot.arm_positions_rad
    config = load_config("planning.yaml")
    limits = ArmLimits.from_config(load_config("motion.yaml")["arm_limits"])
    planner = PathPlanner(robot, config)
    gauge = CollisionChecker(
        robot, DISTANCE_RANGE_M, config["joint_reach_m"], config["max_motion_per_check_m"]
    )
    rng = np.random.default_rng(args.seed)
    goals, blocked = sample_goals(args.count + 1, rng, IkSolver(load_config("ik.yaml")), planner.checker, ready)
    place_arm(robot, goals[0])
    robot.set_arm_targets(goals[0])

    if args.headless:
        moves = run(robot, planner, gauge, goals, rng, limits, config, RealTimeView(robot, None))
        return 0 if report(moves, blocked) else 1
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        moves = run(robot, planner, gauge, goals, rng, limits, config, RealTimeView(robot, viewer))
        if moves:
            report(moves, blocked)
        print("Close the window to exit.")
        while viewer.is_running():
            time.sleep(0.1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
