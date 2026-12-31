"""Records the classical controller as if it had used the actions of `BenchEnv`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from rivet.control import ArmLimits, IkSolver
from rivet.envs import CONFIG_NAMES, BenchEnv, encode_action
from rivet.grasping import ArmMover, load_grasps
from rivet.planning import PathPlanner
from rivet.sim import ARM_JOINTS
from rivet.tasks import Command, ContactMonitor, TaskRunner, TaskScene, find_problems, load_layout, read_poses

DATA_CONFIG_NAMES = (*CONFIG_NAMES, "planning")

# An action is the target at the end of its period, and `TargetSmoother` trails its targets by half a
# period. Taking the controller's target 1.5 periods after the observation makes up for both.
_AHEAD_PERIODS = 1.5


@dataclass(frozen=True)
class Demonstration:
    """One attempt to move one object, at the policy rate."""

    name: str
    kind: str
    place: str
    placed: bool
    """True if the controller put the object down where it wanted."""
    observations: dict[str, np.ndarray]
    """Images and robot state by name; the first axis is time."""
    actions: np.ndarray
    """The action that followed each observation."""


@dataclass(frozen=True)
class Recording:
    """One command, from the reset to the end of the last move."""

    command: Command
    demonstrations: list[Demonstration]
    problems: list[str]
    """What went wrong, judged from the final object poses. Empty for a success."""

    @property
    def actions(self) -> np.ndarray:
        """The actions of all moves in a row, which replay the whole command after the same reset."""
        return np.concatenate([d.actions for d in self.demonstrations])


class Recorder:
    """Lets the classical controller solve the scene of an environment and writes down what it does."""

    def __init__(self, env: BenchEnv, configs: Mapping[str, Mapping[str, Any]]) -> None:
        """`configs` holds the content of the files in `DATA_CONFIG_NAMES` by name."""
        self._env = env
        self._configs = configs
        self._layout = load_layout(configs["tasks"])
        self._grasps = load_grasps(configs["grasping"])
        self._limits = ArmLimits.from_config(configs["motion"]["arm_limits"])

    def record(
        self, seed: int, task: str | None = None, mode: str = "some", scene: TaskScene | None = None
    ) -> Recording:
        """Reset the environment with a seed and record one command.

        `env.reset(seed=seed, options={"task": task, "mode": mode})` gives the same start again.
        With `scene`, this scene is recorded instead of a random one.
        """
        env, configs = self._env, self._configs
        options = {"mode": mode, "scene": scene} | ({"task": task} if task else {})
        env.reset(seed=seed, options=options)
        robot, scene = env.robot, env.scene
        before = read_poses(robot)
        monitor = ContactMonitor(robot, self._limits.speed_rad_s)
        every = round(env.period_s / robot.model.opt.timestep)
        observations: list[dict[str, np.ndarray]] = []
        attempts: list[int] = []
        arm_targets, hand_targets = [], []

        def write_down() -> None:
            if len(arm_targets) % every == 0:
                observations.append(env.observe())
                attempts.append(len(runner.result.moves))
            arm_targets.append(robot.arm_command_rad)
            hand_targets.append(robot.hand_targets_rad)

        def on_step() -> bool:
            monitor.update(runner.moving)
            write_down()
            return True

        planner = PathPlanner(robot, configs["planning"])
        mover = ArmMover(robot, IkSolver(configs["ik"]), planner, self._limits, configs, on_step)
        runner = TaskRunner(mover, self._layout, self._grasps, configs)
        write_down()
        result = runner.run(scene.command, scene.kinds, np.random.default_rng((seed, 1)))
        # The last targets are kept for a moment, because the actions trail the controller.
        for _ in range(every):
            robot.step()
            write_down()

        problems = find_problems(
            scene.command, self._layout, env.items, scene.kinds, before, read_poses(robot), configs["tasks"]
        )
        if not result.finished:
            problems.insert(0, result.reason)
        if monitor.collisions:
            problems.append(f"collision: {', '.join(sorted(monitor.collisions))}")
        if monitor.speed_ratio > 1.0:
            problems.append("too fast")

        actions = self._actions(np.array(arm_targets), np.array(hand_targets), len(observations), every)
        # Observations after the last attempt still belong to it.
        numbers = np.minimum(attempts, len(result.moves) - 1)
        demonstrations = []
        for number, move in enumerate(result.moves):
            rows = np.flatnonzero(numbers == number)
            demonstrations.append(
                Demonstration(
                    name=move.name,
                    kind=scene.kinds[move.name],
                    place=move.place,
                    placed=move.reason == "placed",
                    observations={k: np.stack([observations[i][k] for i in rows]) for k in observations[0]},
                    actions=actions[rows],
                )
            )
        return Recording(scene.command, demonstrations, problems)

    def _actions(self, arm: np.ndarray, hand: np.ndarray, count: int, every: int) -> np.ndarray:
        """Hand poses and finger targets of the controller at the times the actions stand for."""
        model = self._env.robot.model
        data = mujoco.MjData(model)
        joints = [model.joint(name).qposadr[0] for name in ARM_JOINTS]
        site = data.site("grasp_tcp")
        actions = []
        for k in range(count):
            i = min(round((k + _AHEAD_PERIODS) * every), len(arm) - 1)
            data.qpos[joints] = arm[i]
            mujoco.mj_kinematics(model, data)
            actions.append(encode_action(site.xpos, site.xmat.reshape(3, 3), hand[i]))
        return np.stack(actions)
