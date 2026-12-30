"""Move the arm through the demo poses and report speed, acceleration, tracking error and jerk.

Run from any folder:  python scripts/demo_trajectory.py [--headless]
"""

import argparse
import math
import time
from pathlib import Path

import mujoco.viewer
import numpy as np
import yaml

from rivet.control import ArmLimits, JointTrajectory
from rivet.sim import ARM_JOINTS, Robot

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "motion.yaml"
STEPS_PER_FRAME = 8  # about 60 frames per second with 2 ms physics steps


def open_viewer(robot):
    """Open a window that shows only the scene. Tab and Shift+Tab bring the side panels back."""
    viewer = mujoco.viewer.launch_passive(robot.model, robot.data, show_left_ui=False, show_right_ui=False)
    # The window ignores the direction of view in the scene file and would start behind the robot.
    with viewer.lock():
        mujoco.mjv_defaultFreeCamera(robot.model, viewer.cam)
    return viewer


class RealTimeView:
    """Shows the simulation at real speed. Does nothing without a viewer."""

    def __init__(self, robot, viewer):
        self.robot = robot
        self.viewer = viewer
        self.steps = 0
        self.start = time.perf_counter()

    def update(self):
        """Call after every physics step. Returns False once the window is closed."""
        if self.viewer is None:
            return True
        self.steps += 1
        if self.steps % STEPS_PER_FRAME == 0:
            self.viewer.sync()
            ahead = self.steps * self.robot.model.opt.timestep - (time.perf_counter() - self.start)
            if ahead > 0:
                time.sleep(ahead)
        return self.viewer.is_running()


def load_poses(robot, entries):
    """Arm positions of each demo pose, as (name, positions) pairs."""
    poses = []
    for entry in entries:
        robot.reset(entry["keyframe"])
        positions = robot.arm_positions_rad
        for joint, value in entry.get("joints_rad", {}).items():
            positions[ARM_JOINTS.index(joint)] = value
        poses.append((entry["name"], positions))
    return poses


def run_move(robot, trajectory, settle_time_s, view):
    """Follow a trajectory. Returns the measured motion, or None if the window was closed."""
    dt = robot.model.opt.timestep
    speeds = [robot.arm_speeds_rad_s]
    lag = 0.0
    contacts = 0
    for i in range(1, math.ceil((trajectory.duration_s + settle_time_s) / dt) + 1):
        target, _, _ = trajectory.sample(i * dt)
        robot.set_arm_targets(target)
        robot.step()
        speeds.append(robot.arm_speeds_rad_s)
        lag = max(lag, float(np.abs(target - robot.arm_positions_rad).max()))
        contacts = max(contacts, robot.data.ncon)
        if not view.update():
            return None
    speeds = np.array(speeds)
    return {
        "speeds": speeds,
        "accelerations": np.diff(speeds, axis=0) / dt,
        "jerks": np.diff(speeds, n=2, axis=0) / dt**2,
        "lag_rad": lag,
        "final_error_rad": float(np.abs(target - robot.arm_positions_rad).max()),
        "contacts": contacts,
    }


def run_demo(robot, poses, limits, settle_time_s, view):
    print(
        f"{'move':<26}{'time':>7}{'speed':>8}{'accel':>8}{'lag':>8}{'final':>9}{'jerk':>9}{'contacts':>10}\n"
        f"{'':<26}{'s':>7}{'% lim':>8}{'% lim':>8}{'deg':>8}{'deg':>9}{'rad/s^3':>9}"
    )
    for (start_name, start), (goal_name, goal) in zip(poses, poses[1:]):
        trajectory = JointTrajectory(start, goal, limits)
        result = run_move(robot, trajectory, settle_time_s, view)
        if result is None:
            print("Window closed before the demo finished.")
            return
        speed_ratio = (np.abs(result["speeds"]) / limits.speed_rad_s).max()
        acceleration_ratio = (np.abs(result["accelerations"]) / limits.acceleration_rad_s2).max()
        print(
            f"{start_name + ' > ' + goal_name:<26}{trajectory.duration_s:>7.2f}"
            f"{100 * speed_ratio:>8.1f}{100 * acceleration_ratio:>8.1f}"
            f"{math.degrees(result['lag_rad']):>8.2f}{math.degrees(result['final_error_rad']):>9.3f}"
            f"{np.abs(result['jerks']).max():>9.1f}{result['contacts']:>10d}"
        )


def main():
    parser = argparse.ArgumentParser(description="Smooth trajectory demo")
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    demo = config["demo"]
    limits = ArmLimits.from_config(config["arm_limits"])
    robot = Robot(demo["scene"])
    poses = load_poses(robot, demo["poses"])
    robot.reset(demo["poses"][0]["keyframe"])

    if args.headless:
        run_demo(robot, poses, limits, demo["settle_time_s"], RealTimeView(robot, None))
        return
    with open_viewer(robot) as viewer:
        run_demo(robot, poses, limits, demo["settle_time_s"], RealTimeView(robot, viewer))
        print("Close the window to exit.")
        while viewer.is_running():
            time.sleep(0.1)


if __name__ == "__main__":
    main()
