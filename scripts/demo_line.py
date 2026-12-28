"""Lower and raise the hand on a vertical 10 cm line above random targets and report the accuracy.

Run from any folder:  python scripts/demo_line.py [--headless] [--count 5] [--seed 0]
"""

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np
import yaml

from check_ik import sample_target
from demo_trajectory import RealTimeView
from rivet.control import ArmLimits, IkSolver, JointTrajectory, downward_rotation, plan_line
from rivet.sim import Robot

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCENE = "scenes/bench_empty.xml"
LINE_LENGTH_M = 0.1
SETTLE_TIME_S = 0.3
REQUIRED_SUCCESS_RATE = 0.95
# Acceptance criteria of M1
MAX_POSITION_ERROR_M = 0.002
MAX_ANGLE_ERROR_RAD = math.radians(1.0)


def load_config(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def angle_between(rotation_a, rotation_b):
    # Written with the matrix difference, because the arc cosine is inexact for small angles.
    return 2 * math.asin(min(1.0, np.linalg.norm(rotation_a - rotation_b) / math.sqrt(8)))


def execute(robot, trajectory, limits, view, line=None):
    """Follow a trajectory. Returns the measured motion, or None if the window was closed.

    `line` is the start position, end position and hand rotation to compare the hand with.
    """
    dt = robot.model.opt.timestep
    speeds, positions, angles_rad = [robot.arm_speeds_rad_s], [], []
    contact_steps = 0
    for i in range(1, math.ceil((trajectory.duration_s + SETTLE_TIME_S) / dt) + 1):
        position, speed, _ = trajectory.sample(i * dt)
        robot.set_arm_targets(position, speed)
        robot.step()
        speeds.append(robot.arm_speeds_rad_s)
        contact_steps += robot.data.ncon > 0
        if line is not None:
            hand_position, hand_rotation = robot.site_pose("grasp_tcp")
            positions.append(hand_position)
            angles_rad.append(angle_between(hand_rotation, line[2]))
        if not view.update():
            return None
    speeds = np.array(speeds)
    result = {
        "duration_s": trajectory.duration_s,
        "contact_steps": contact_steps,
        "speed_ratio": (np.abs(speeds) / limits.speed_rad_s).max(),
        "acceleration_ratio": (np.abs(np.diff(speeds, axis=0)) / dt / limits.acceleration_rad_s2).max(),
        "jerk_rad_s3": np.abs(np.diff(speeds, n=2, axis=0)).max() / dt**2,
    }
    if line is not None:
        begin, end, _ = line
        direction = (end - begin) / np.linalg.norm(end - begin)
        offsets = np.array(positions) - begin
        sideways = offsets - np.outer(offsets @ direction, direction)
        result |= {
            "off_line_m": np.linalg.norm(sideways, axis=1).max(),
            "angle_rad": max(angles_rad),
            "final_error_m": np.linalg.norm(positions[-1] - end),
            "final_angle_rad": angles_rad[-1],
        }
    return result


def run(robot, solver, count, rng, limits, planned_limits, line_config, view):
    """Visit the targets one after another. Returns the measured lines and moves between them."""
    ready = robot.arm_positions_rad
    current = ready
    lines, moves = {"down": [], "up": []}, []
    for number in range(1, count + 1):
        target, roll = sample_target(rng)
        rotation = downward_rotation(roll)
        hover = target + [0.0, 0.0, LINE_LENGTH_M]
        label = f"target {number} (x={target[0]:+.3f} y={target[1]:+.3f} m, roll={math.degrees(roll):+.1f} deg)"

        # Both lines are planned before the arm moves, so it never stops halfway.
        solution = solver.solve_goal(hover, rotation, ready)
        if solution is None:
            print(f"{label}: hover pose out of reach")
            continue
        above = solution.arm_positions_rad
        down = plan_line(solver, above, hover, target, rotation, planned_limits, **line_config)
        if down is None:
            print(f"{label}: line out of reach")
            continue
        below = down.sample(down.duration_s)[0]
        up = plan_line(solver, below, target, hover, rotation, planned_limits, **line_config)
        if up is None:
            print(f"{label}: retreat out of reach")
            continue

        results = []
        for trajectory, line in (
            (JointTrajectory(current, above, planned_limits), None),
            (down, (hover, target, rotation)),
            (up, (target, hover, rotation)),
        ):
            result = execute(robot, trajectory, limits, view, line)
            if result is None:
                print("Window closed before the demo finished.")
                return None
            results.append(result)
        for group, result in zip((moves, lines["down"], lines["up"]), results):
            group.append(result)
        current = up.sample(up.duration_s)[0]
        if view.viewer is not None:
            print(
                f"{label}: {1000 * lines['down'][-1]['off_line_m']:.2f} mm from the line going down, "
                f"{1000 * lines['up'][-1]['off_line_m']:.2f} mm going up"
            )
    return lines, moves


def meets_criteria(line):
    return (
        line["contact_steps"] == 0
        and line["speed_ratio"] <= 1.0
        and max(line["off_line_m"], line["final_error_m"]) <= MAX_POSITION_ERROR_M
        and line["final_angle_rad"] <= MAX_ANGLE_ERROR_RAD
    )


def report(lines, moves, count):
    passed = sum(meets_criteria(d) and meets_criteria(u) for d, u in zip(lines["down"], lines["up"]))
    print(f"both lines planned        {len(lines['down'])}/{count}")
    print(f"both lines meet criteria  {passed}/{count}")
    print(f"moves between lines with contact  {sum(m['contact_steps'] > 0 for m in moves)}/{len(moves)}")
    for label, group in lines.items():
        if not group:
            continue
        worst = {key: max(line[key] for line in group) for key in group[0]}
        print(
            f"{label:<6}off the line {1000 * worst['off_line_m']:.2f} mm (mean of the lines "
            f"{1000 * np.mean([line['off_line_m'] for line in group]):.2f} mm), "
            f"angle {math.degrees(worst['angle_rad']):.3f} deg\n"
            f"{'':<6}final error {1000 * worst['final_error_m']:.3f} mm and "
            f"{math.degrees(worst['final_angle_rad']):.3f} deg; "
            f"lines with contact {sum(line['contact_steps'] > 0 for line in group)}\n"
            f"{'':<6}time {min(line['duration_s'] for line in group):.2f} to {worst['duration_s']:.2f} s; "
            f"speed {100 * worst['speed_ratio']:.1f}% and "
            f"acceleration {100 * worst['acceleration_ratio']:.1f}% of the limits; "
            f"jerk {worst['jerk_rad_s3']:.1f} rad/s^3"
        )
    return passed >= REQUIRED_SUCCESS_RATE * count


def main():
    parser = argparse.ArgumentParser(description="Straight approach and retreat demo")
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    parser.add_argument("--count", type=int, default=5, help="number of targets")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    robot = Robot(SCENE)
    motion = load_config("motion.yaml")
    limits = ArmLimits.from_config(motion["arm_limits"])
    planned_limits = limits.scaled(load_config("planning.yaml")["limit_share"])
    solver = IkSolver(load_config("ik.yaml"))
    rng = np.random.default_rng(args.seed)
    settings = (robot, solver, args.count, rng, limits, planned_limits, motion["line"])

    if args.headless:
        return 0 if report(*run(*settings, RealTimeView(robot, None)), args.count) else 1
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        results = run(*settings, RealTimeView(robot, viewer))
        if results is not None:
            report(*results, args.count)
        print("Close the window to exit.")
        while viewer.is_running():
            time.sleep(0.1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
