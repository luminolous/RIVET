"""The bench as a `gymnasium` environment: images and robot state in, hand pose and fingers out."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import gymnasium
import mujoco
import numpy as np

from rivet.control import ArmLimits, IkSolver, JointTrajectory, TargetSmoother
from rivet.envs.actions import ACTION_SIZE, HAND, POSITION, decode_rotation, encode_action
from rivet.envs.observation import STATE_SIZES, Observer
from rivet.grasping import load_grasps
from rivet.sim import HAND_JOINTS, Robot, load_objects
from rivet.tasks import (
    MODES,
    TASKS,
    Command,
    ContactMonitor,
    TaskLayout,
    TaskScene,
    find_problems,
    has_tipped,
    load_layout,
    read_poses,
    sample_scene,
)

CONFIG_NAMES = ("environment", "grasping", "ik", "motion", "objects", "observation", "tasks")
SCENE = "scenes/bench_tasks.xml"


class BenchEnv(gymnasium.Env):
    """One command, such as `sort screw left_bin`, in one random scene.

    An episode ends when the command is done, when it can no longer succeed, or at the time limit.
    The reward is 1 for success and 0 otherwise. Success means the same as in `scripts/test_tasks.py`:
    every named object rests in its place, no other object moved, nothing collided, and no arm joint was
    faster than its limit.

    The observation holds camera images and robot state. The command is in `info`, not in the
    observation, because the policy gets it as a sentence. Exact object poses are in neither.
    """

    metadata = {"render_modes": []}

    def __init__(
        self, configs: Mapping[str, Mapping[str, Any]], task: str | None = None, mode: str = "some"
    ) -> None:
        """`configs` holds the content of the files in `CONFIG_NAMES` by name.

        Without `task`, every reset draws one. `mode` is `some` or `all`, as in `sample_scene`.
        """
        self._configs = configs
        self._config = configs["environment"]
        self._task, self._mode = self._checked(task, mode)
        self._layout = load_layout(configs["tasks"])
        self.items = {n: i for n, i in load_objects(configs["objects"]).items() if not i.held_back}
        """The objects that can appear, by kind."""
        self._grasps = load_grasps(configs["grasping"])
        self._limits = ArmLimits.from_config(configs["motion"]["arm_limits"])
        self._ik = IkSolver(configs["ik"])
        self.period_s = 1.0 / self._config["policy_rate_hz"]
        self._observer: Observer | None = None
        self.robot: Robot | None = None
        """The simulated robot. For the classical controller and tests; a policy must not use it."""
        self.scene: TaskScene | None = None
        """The scene with its exact start poses. The same restriction applies."""
        self.on_step: Callable[[], None] | None = None
        """Called after every physics step of `step`. For recording and display; it must not change anything."""

        low, high = np.full(ACTION_SIZE, -1.0), np.full(ACTION_SIZE, 1.0)
        low[POSITION], high[POSITION] = np.array([self._config["workspace_m"][axis] for axis in "xyz"]).T
        self._hand_limits_rad = Robot(SCENE).hand_limits_rad
        low[HAND], high[HAND] = self._hand_limits_rad.T
        self.action_space = gymnasium.spaces.Box(low.astype(np.float32), high.astype(np.float32))
        spaces = {}
        for name, view in configs["observation"]["cameras"].items():
            width, height = view["image_size"]
            spaces[name] = gymnasium.spaces.Box(0, 255, (height, width, 3), np.uint8)
        for name, size in STATE_SIZES.items():
            spaces[name] = gymnasium.spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self.observation_space = gymnasium.spaces.Dict(spaces)

    @property
    def layout(self) -> TaskLayout:
        """All places and slots."""
        return self._layout

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Draw a new scene. `options` may hold `task` and `mode` for this episode only.

        It may also hold `command`, a `Command` that is used instead of a random one of its task.
        Instead of these, it may hold `scene`, a `TaskScene` to start from. Then nothing is drawn. The same objects
        can so be used with another command.
        """
        super().reset(seed=seed)
        options = options or {}
        task, mode = self._checked(options.get("task", self._task), options.get("mode", self._mode))
        self.scene = options.get("scene")
        if self.scene is None:
            command = options.get("command")
            if command is not None:
                task = command.task
            if task is None:
                task = TASKS[self.np_random.integers(len(TASKS))]
            self.scene = sample_scene(
                task, self._layout, self.items, self._grasps, self._configs["tasks"]["scenes"], self.np_random, mode,
                command,
            )
        self.close()
        self.robot = robot = Robot(SCENE, self.scene.kinds)
        for name, start in self.scene.starts.items():
            robot.set_object_pose(name, *start)
        robot.step(round(self._config["settle_time_s"] / robot.model.opt.timestep))
        self._observer = Observer(robot, self._configs["observation"])
        self._ready = robot.arm_targets_rad, robot.hand_targets_rad, robot.site_pose("grasp_tcp")[0][2]
        self._begin()
        return self.observe(), self._info(False, "")

    def resume(self, command: Command, kinds: Mapping[str, str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Go on in the present scene with a new command. The robot must stand still with an empty hand.

        `kinds` are the objects that the command deals with. All others must stay where they are now.
        """
        if self.robot is None:
            raise RuntimeError("call reset before resume")
        self.scene = replace(self.scene, command=command, kinds=dict(kinds))
        self._begin()
        return self.observe(), self._info(False, "")

    def return_to_ready(self) -> None:
        """Lift the empty hand and move the arm back to where every scene begins.

        This is a fixed motion and not part of any policy. It uses no object poses.
        """
        arm, hand, height = self._ready
        position, rotation = self._hand_pose
        above = np.array([*position[:2], max(position[2], height)])
        for _ in range(round(self._config["lift_time_s"] / self.period_s)):
            self.step(encode_action(above, rotation, hand))
        limits = self._limits.scaled(self._config["limit_share"])
        way = JointTrajectory(self.robot.arm_targets_rad, arm, limits)
        dt, steps = self.robot.model.opt.timestep, round(self.period_s / self.robot.model.opt.timestep)
        for i in range(1, math.ceil((way.duration_s + self._config["settle_time_s"]) / dt) + 1):
            self.robot.set_arm_targets(*way.sample(i * dt)[:2])
            self.robot.step()
            if self.on_step is not None:
                self.on_step()
            if i % steps == 0:
                self.observe()  # keeps the camera images fresh for those who watch

    def _begin(self) -> None:
        """Start to count, judge and smooth afresh from the present state."""
        robot, command = self.robot, self.scene.command
        if command.kind is not None and command.kind not in self.scene.kinds.values():
            raise ValueError(f"no {command.kind} in the scene, cannot {command.task}")
        self._named = [name for name, kind in self.scene.kinds.items() if command.kind in (None, kind)]
        self._before = read_poses(robot)
        self._monitor = ContactMonitor(robot, self._limits.speed_rad_s)
        joints = [robot.model.joint(f"{name}_free").dofadr[0] for name in robot.objects]
        self._object_speeds = np.array(joints)[:, None] + np.arange(6)
        arm, hand = robot.arm_targets_rad, robot.hand_targets_rad
        finger_speed = max(self._configs["grasping"]["hand"]["speed_rad_s"].values())
        limits = self._limits.scaled(self._config["limit_share"])
        self._arm = TargetSmoother(
            arm, limits.speed_rad_s, limits.acceleration_rad_s2, robot.arm_limits_rad, self.period_s
        )
        # The fingers may reach full speed within one period, like in the classical controller.
        self._fingers = TargetSmoother(
            hand,
            np.full(len(HAND_JOINTS), finger_speed),
            np.full(len(HAND_JOINTS), 2 * finger_speed / self.period_s),
            robot.hand_limits_rad,
            self.period_s,
        )
        self._arm_goal = arm
        self._hand_pose = robot.site_pose("grasp_tcp")
        self._unreachable = 0
        self._steps = 0
        count = 1 if command.task == "fetch" else len(self._named)
        self._max_steps = round(self._configs["tasks"]["run"]["time_limit_s"] * count / self.period_s)

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Move toward the hand pose and finger targets of `encode_action` for one period.

        Values outside the action space are clipped. If the arm cannot reach the pose, it goes as
        far toward it as it can, and `unreachable` in `info` goes up by one.
        """
        if self.robot is None:
            raise RuntimeError("call reset before step")
        action = np.asarray(action, dtype=float)
        if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError(f"expected {ACTION_SIZE} finite values, got {action}")
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._solve_arm(action)
        self._arm.add(self._arm_goal)
        self._fingers.add(action[HAND])

        robot, dt = self.robot, self.robot.model.opt.timestep
        at_rest = True
        for i in range(1, round(self.period_s / dt) + 1):
            robot.set_arm_targets(*self._arm.sample(i * dt))
            robot.set_hand_targets(self._fingers.sample(i * dt)[0])
            robot.step()
            if self.on_step is not None:
                self.on_step()
            self._monitor.update(self._monitor.held_object(self._named))
            at_rest = at_rest and self._objects_at_rest()
        self._steps += 1

        done, failure = self._judge(at_rest)
        success = done and not self._monitor.collisions and self._monitor.speed_ratio <= 1.0
        terminated = done or bool(failure)
        truncated = not terminated and self._steps >= self._max_steps
        info = self._info(success, failure or ("timeout" if truncated else ""))
        return self.observe(), float(success), terminated, truncated, info

    def observe(self) -> dict[str, np.ndarray]:
        """The present observation. For recording the classical controller, which does not use `step`."""
        state = {name: values.astype(np.float32) for name, values in self._observer.state().items()}
        return {**self._observer.images(), **state}

    def close(self) -> None:
        """Free the graphics memory."""
        if self._observer is not None:
            self._observer.close()
            self._observer = None

    @staticmethod
    def _checked(task: str | None, mode: str) -> tuple[str | None, str]:
        if task is not None and task not in TASKS:
            raise ValueError(f"unknown task {task!r}; available: {TASKS}")
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; available: {MODES}")
        return task, mode

    def _solve_arm(self, action: np.ndarray) -> None:
        """Follow the hand pose from the last one in small steps, so the arm never changes its posture."""
        begin, begin_rotation = self._hand_pose
        rotation = decode_rotation(action)
        if rotation is None:
            rotation = begin_rotation
        turn = np.empty(3)
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, (rotation @ begin_rotation.T).ravel())
        mujoco.mju_quat2Vel(turn, quaternion, 1.0)
        angle = np.linalg.norm(turn)
        axis = turn / max(angle, 1e-12)
        count = self._config["ik_steps_per_action"]
        for i in range(1, count + 1):
            share = i / count
            partial = np.empty(9)
            mujoco.mju_axisAngle2Quat(quaternion, axis, share * angle)
            mujoco.mju_quat2Mat(partial, quaternion)
            position = begin + share * (action[POSITION] - begin)
            turned = partial.reshape(3, 3) @ begin_rotation
            solution = self._ik.follow(position, turned, self._arm_goal)
            if solution is None:
                self._unreachable += 1
                return
            self._arm_goal = solution.arm_positions_rad
            self._hand_pose = position, turned

    def _objects_at_rest(self) -> bool:
        speeds, limits = self.robot.data.qvel[self._object_speeds], self._config["rest_speed"]
        return bool(
            (np.linalg.norm(speeds[:, :3], axis=1) < limits["linear_m_s"]).all()
            and (np.linalg.norm(speeds[:, 3:], axis=1) < limits["angular_rad_s"]).all()
        )

    def _judge(self, at_rest: bool) -> tuple[bool, str]:
        """Whether the command is done, and why it can no longer succeed, if so."""
        robot, kinds, config = self.robot, self.scene.kinds, self._configs["tasks"]
        poses = read_poses(robot)
        for name in robot.objects:
            if poses[name][0][2] < -config["judge"]["max_height_m"]:
                return False, f"{name} fell off the bench"
            shift_m = np.linalg.norm(poses[name][0] - self._before[name][0])
            if name not in kinds and shift_m > config["judge"]["max_shift_m"]:
                return False, f"{name} was moved, but not named"
        if not at_rest or self._monitor.held_object(robot.objects):
            return False, ""
        for name in kinds:
            if has_tipped(kinds[name], poses[name][1], config["rest"]):
                return False, f"{name} tipped over"
        problems = find_problems(
            self.scene.command, self._layout, self.items, kinds, self._before, poses, config
        )
        moved = [problem for problem in problems if "was moved" in problem]
        return not problems, moved[0] if moved else ""

    def _info(self, success: bool, failure: str) -> dict[str, Any]:
        command = self.scene.command
        return {
            "command": {"task": command.task, "kind": command.kind, "place": command.place},
            "success": success,
            "failure": failure,
            "collisions": sorted(self._monitor.collisions),
            "unreachable": self._unreachable,
            "speed_ratio": self._monitor.speed_ratio,
        }
