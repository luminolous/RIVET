#!/usr/bin/env python3
"""M1 motion test: drive every RIVET joint and the gripper through ros2_control and report PASS/FAIL.

Run against a running simulation (or mock hardware):
    ros2 run rivet_gazebo m1_motion_test.py
    ros2 run rivet_gazebo m1_motion_test.py --only gripper
    ros2 run rivet_gazebo m1_motion_test.py --only hold --hold-seconds 10

Each goal is sent, its result checked, then the final error is measured from /joint_states
after a settle time, so steady-state error is reported rather than the controller's own verdict.
The hold test keeps a pose, samples /joint_states for drift and peak velocity, and estimates
the real-time factor from /clock.
"""
import argparse
import math
import sys
import time
from dataclasses import dataclass, field

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, ParallelGripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint


@dataclass(frozen=True)
class ArmJoint:
    name: str
    lower: float
    upper: float
    velocity: float
    prismatic: bool = False


# Limits from .agents/robot_reference.md / rivet.urdf.xacro (m, rad, m/s, rad/s).
ARM_JOINTS = [
    ArmJoint("rail_joint", 0.0, 1.28, 0.30, prismatic=True),
    ArmJoint("base_yaw_joint", -2.96705973, 2.96705973, 1.57079633),
    ArmJoint("shoulder_joint", -1.57079633, 1.83259571, 1.04719755),
    ArmJoint("elbow_joint", -2.0943951, 2.0943951, 1.04719755),
    ArmJoint("wrist_roll_1_joint", -3.14159265, 3.14159265, 2.0943951),
    ArmJoint("wrist_pitch_joint", -2.0943951, 2.0943951, 2.0943951),
    ArmJoint("wrist_roll_2_joint", -3.14159265, 3.14159265, 2.0943951),
]
ARM_NAMES = [j.name for j in ARM_JOINTS]

# Combined poses, J0..J6. The S7 audit pose (J2 = 80 deg) reaches below the bench top, so the
# test uses J2 = 60 deg instead (owner decision, M1.5): TCP about 87 mm above the bench.
COMBINED_POSES = {
    "s7_variant": [0.64, math.radians(-60), math.radians(60), math.radians(50), 0.0, math.radians(40), 0.0],
    "far_reach_horizontal": [0.0, 0.0, math.radians(90), 0.0, 0.0, 0.0, 0.0],
    "mixed_all_joints": [1.0, math.radians(45), math.radians(30), math.radians(90),
                         math.radians(90), math.radians(-60), math.radians(45)],
}

GRIPPER_JOINT = "finger_left_joint"
MIMIC_JOINT = "finger_right_joint"
GRIPPER_TARGETS = [0.0, 0.015, 0.040, 0.0]  # m per finger

ARM_TOL_PRISMATIC = 0.001  # m
ARM_TOL_REVOLUTE = math.radians(0.5)
GRIPPER_TOL = 0.001  # m
SYMMETRY_TOL = 0.001  # m

# Hold test: (label, arm pose, gripper opening per finger in m). Drift limits from the M1 milestone.
HOLD_POSES = [
    ("hold zero pose", [0.0] * 7, 0.0),
    ("hold far_reach_horizontal", COMBINED_POSES["far_reach_horizontal"], 0.040),
]
HOLD_DRIFT_PRISMATIC = 0.002  # m
HOLD_DRIFT_REVOLUTE = math.radians(1.0)

SPEED_FRACTION = 0.5  # of the URDF velocity limit
MIN_DURATION_S = 2.0
SETTLE_S = 1.0
SERVER_TIMEOUT_S = 10.0


@dataclass
class Result:
    label: str
    passed: bool
    details: list = field(default_factory=list)


class MotionTest(Node):
    def __init__(self):
        super().__init__("m1_motion_test")
        self._positions: dict[str, float] = {}
        self._samples: list[tuple[dict, dict]] | None = None  # (positions, velocities) while holding
        self._sim_time: float | None = None
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)
        self.create_subscription(Clock, "/clock", self._on_clock, qos_profile_sensor_data)
        self._arm = ActionClient(self, FollowJointTrajectory, "/rail_arm_controller/follow_joint_trajectory")
        self._gripper = ActionClient(self, ParallelGripperCommand, "/gripper_controller/gripper_cmd")
        self.results: list[Result] = []

    def _on_joint_states(self, msg: JointState) -> None:
        self._positions.update(zip(msg.name, msg.position))
        if self._samples is not None:
            self._samples.append((dict(zip(msg.name, msg.position)), dict(zip(msg.name, msg.velocity))))

    def _on_clock(self, msg: Clock) -> None:
        self._sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def spin_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_ready(self, need_arm: bool, need_gripper: bool) -> bool:
        end = time.monotonic() + SERVER_TIMEOUT_S
        while not all(n in self._positions for n in ARM_NAMES + [GRIPPER_JOINT, MIMIC_JOINT]):
            if time.monotonic() > end:
                self.get_logger().error("No complete /joint_states received")
                return False
            rclpy.spin_once(self, timeout_sec=0.1)
        if need_arm and not self._arm.wait_for_server(timeout_sec=SERVER_TIMEOUT_S):
            self.get_logger().error("rail_arm_controller action server not available")
            return False
        if need_gripper and not self._gripper.wait_for_server(timeout_sec=SERVER_TIMEOUT_S):
            self.get_logger().error("gripper_controller action server not available")
            return False
        return True

    def _send(self, client: ActionClient, goal, timeout_s: float):
        goal_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, goal_future, timeout_sec=SERVER_TIMEOUT_S)
        handle = goal_future.result()
        if handle is None or not handle.accepted:
            return None
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=timeout_s)
        if not result_future.done():
            handle.cancel_goal_async()
            return None
        return result_future.result().result

    def move_arm(self, label: str, target: list[float]) -> None:
        duration = MIN_DURATION_S
        for joint, goal in zip(ARM_JOINTS, target):
            duration = max(duration, abs(goal - self._positions[joint.name]) / (joint.velocity * SPEED_FRACTION))

        point = JointTrajectoryPoint()
        point.positions = list(target)
        point.time_from_start = Duration(sec=int(duration), nanosec=int((duration % 1.0) * 1e9))
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_NAMES
        goal.trajectory.points = [point]

        print(f"[arm] {label} ({duration:.1f} s) ...", flush=True)
        result = self._send(self._arm, goal, timeout_s=duration + 10.0)
        self.spin_for(SETTLE_S)

        if result is None:
            self.results.append(Result(label, False, ["goal rejected or timed out"]))
            return
        passed = result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
        details = [] if passed else [f"controller error_code {result.error_code}: {result.error_string}"]
        for joint, goal_pos in zip(ARM_JOINTS, target):
            error = self._positions[joint.name] - goal_pos
            if joint.prismatic:
                ok = abs(error) <= ARM_TOL_PRISMATIC
                details.append(f"{joint.name:20s} {error * 1000:+8.3f} mm {'ok' if ok else 'FAIL'}")
            else:
                ok = abs(error) <= ARM_TOL_REVOLUTE
                details.append(f"{joint.name:20s} {math.degrees(error):+8.3f} deg {'ok' if ok else 'FAIL'}")
            passed = passed and ok
        self.results.append(Result(label, passed, details))

    def move_gripper(self, target: float) -> None:
        label = f"gripper {target * 1000:.0f} mm"
        goal = ParallelGripperCommand.Goal()
        goal.command.name = [GRIPPER_JOINT]
        goal.command.position = [target]

        print(f"[gripper] {label} ...", flush=True)
        result = self._send(self._gripper, goal, timeout_s=15.0)
        self.spin_for(SETTLE_S)

        if result is None:
            self.results.append(Result(label, False, ["goal rejected or timed out"]))
            return
        left = self._positions[GRIPPER_JOINT]
        right = self._positions[MIMIC_JOINT]
        error = left - target
        asym = left - right
        error_ok = abs(error) <= GRIPPER_TOL
        sym_ok = abs(asym) <= SYMMETRY_TOL
        details = [
            f"reached_goal={result.reached_goal} stalled={result.stalled}",
            f"{GRIPPER_JOINT:20s} {error * 1000:+8.3f} mm {'ok' if error_ok else 'FAIL'}",
            f"left - right         {asym * 1000:+8.3f} mm {'ok' if sym_ok else 'FAIL'}",
        ]
        self.results.append(Result(label, error_ok and sym_ok, details))

    def run_arm(self) -> None:
        zero = [0.0] * len(ARM_JOINTS)
        self.move_arm("zero pose", zero)
        for i, joint in enumerate(ARM_JOINTS):
            for bound in (joint.upper, joint.lower):
                if bound == 0.0:
                    continue
                target = list(zero)
                target[i] = 0.5 * bound
                value = f"{target[i]:.3f} m" if joint.prismatic else f"{math.degrees(target[i]):.1f} deg"
                self.move_arm(f"{joint.name} -> {value}", target)
                self.move_arm(f"{joint.name} -> 0", zero)
        for name, pose in COMBINED_POSES.items():
            self.move_arm(name, pose)
        self.move_arm("zero pose (end)", zero)

    def run_gripper(self) -> None:
        for target in GRIPPER_TARGETS:
            self.move_gripper(target)

    def hold(self, label: str, arm_target: list[float], gripper_target: float, seconds: float) -> None:
        self.move_arm(f"{label}: move", arm_target)
        self.move_gripper(gripper_target)

        print(f"[hold] {label} ({seconds:.0f} s) ...", flush=True)
        sim_start, wall_start = self._sim_time, time.monotonic()
        self._samples = []
        self.spin_for(seconds)
        samples, self._samples = self._samples, None
        sim_end, wall_end = self._sim_time, time.monotonic()

        if not samples:
            self.results.append(Result(label, False, ["no /joint_states samples received"]))
            return
        targets = dict(zip(ARM_NAMES, arm_target))
        targets[GRIPPER_JOINT] = targets[MIMIC_JOINT] = gripper_target
        prismatic = {j.name for j in ARM_JOINTS if j.prismatic} | {GRIPPER_JOINT, MIMIC_JOINT}

        passed = True
        details = [f"{len(samples)} samples; columns: max drift from target, max |velocity|"]
        for name, target in targets.items():
            drift = max(abs(pos[name] - target) for pos, _ in samples if name in pos)
            peak_vel = max((abs(vel[name]) for _, vel in samples if name in vel), default=float("nan"))
            if name in prismatic:
                ok = drift <= HOLD_DRIFT_PRISMATIC
                details.append(f"{name:20s} {drift * 1000:8.3f} mm  {peak_vel * 1000:8.3f} mm/s  {'ok' if ok else 'FAIL'}")
            else:
                ok = drift <= HOLD_DRIFT_REVOLUTE
                details.append(f"{name:20s} {math.degrees(drift):8.3f} deg {math.degrees(peak_vel):8.3f} deg/s {'ok' if ok else 'FAIL'}")
            passed = passed and ok
        if sim_start is not None and sim_end is not None:
            details.append(f"real-time factor ~ {(sim_end - sim_start) / (wall_end - wall_start):.2f}")
        else:
            details.append("real-time factor: no /clock received")
        self.results.append(Result(label, passed, details))

    def run_hold(self, seconds: float) -> None:
        for label, arm_target, gripper_target in HOLD_POSES:
            self.hold(label, arm_target, gripper_target, seconds)
        self.move_gripper(0.0)
        self.move_arm("zero pose (end of hold)", [0.0] * len(ARM_JOINTS))

    def report(self) -> bool:
        print("\n===== M1 motion test summary =====")
        for r in self.results:
            print(f"{'PASS' if r.passed else 'FAIL'}  {r.label}")
            for line in r.details:
                print(f"        {line}")
        passed = sum(r.passed for r in self.results)
        print(f"\n{passed}/{len(self.results)} goals passed")
        return passed == len(self.results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["arm", "gripper", "hold"], help="Run only one part of the test")
    parser.add_argument("--hold-seconds", type=float, default=60.0, help="Duration of each hold (s)")
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])

    rclpy.init()
    node = MotionTest()
    try:
        run_arm = args.only in (None, "arm")
        run_gripper = args.only in (None, "gripper")
        run_hold = args.only in (None, "hold")
        if not node.wait_ready(run_arm or run_hold, run_gripper or run_hold):
            return 2
        if run_arm:
            node.run_arm()
        if run_gripper:
            node.run_gripper()
        if run_hold:
            node.run_hold(args.hold_seconds)
        return 0 if node.report() else 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
