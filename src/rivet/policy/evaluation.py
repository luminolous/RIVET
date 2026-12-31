"""Lets a policy solve scenes and says for each one how it ended and why."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np

from rivet.envs import BenchEnv
from rivet.grasping import load_grasps
from rivet.policy.execution import Policy
from rivet.tasks import Command, TaskScene, sample_scene
from rivet.tasks.places import HAND_OVER_ZONE

LIFTED_M = 0.02


def evaluation_seeds(
    dataset_config: Mapping[str, Any],
    config: Mapping[str, Any],
    split: str,
    count: int,
    first_seed: int | None = None,
) -> range:
    """Seeds of a split that the dataset does not use. `config` is a `configs/policy_*.yaml` file.

    `first_seed` picks other validation scenes than the usual ones. The test scenes are fixed.
    """
    entry, offset = dataset_config["splits"][split], config["evaluation"]["seed_offset"]
    if first_seed is not None:
        if split != "validation" or first_seed < entry["first_seed"] + offset:
            raise ValueError(f"{first_seed} is no first seed for {split} scenes that the dataset leaves free")
        offset = first_seed - entry["first_seed"]
    if offset + count > entry["max_commands"]:
        raise ValueError(f"{split} has no room for {count} scenes after the first {offset}")
    return range(entry["first_seed"] + offset, entry["first_seed"] + offset + count)


def admit_new_objects(configs: Mapping[str, Mapping[str, Any]], may_roll: Collection[str]) -> dict[str, Any]:
    """Configs for a `BenchEnv` in which held-back objects can appear, one object at a time.

    `may_roll` names new objects that lie on a round side. The policy must not be built from these configs.
    """
    objects, tasks = configs["objects"], configs["tasks"]
    entries = {kind: {**entry, "set": "training"} for kind, entry in objects["objects"].items()}
    return {
        **configs,
        "objects": {**objects, "objects": entries},
        "tasks": {
            **tasks,
            "scenes": {**tasks["scenes"], "object_count": [1, 1]},
            "rest": {**tasks["rest"], "may_roll": [*tasks["rest"]["may_roll"], *may_roll]},
        },
    }


def draw_alone(configs: Mapping[str, Mapping[str, Any]], env: BenchEnv, kind: str, seed: int) -> TaskScene:
    """A scene in which one object is to be fetched and nothing else is on the bench. For `admit_new_objects`."""
    command, items = Command("fetch", kind, HAND_OVER_ZONE), {kind: env.items[kind]}
    grasps, rng = load_grasps(configs["grasping"]), np.random.default_rng(seed)
    return sample_scene("fetch", env.layout, items, grasps, configs["tasks"]["scenes"], rng, command=command)


def error_before_touch(estimates_m: np.ndarray, positions_m: np.ndarray, moved_m: float) -> float:
    """Distance along the bench from the object to where it seemed to be, just before it first moved.

    Both arguments are steps x 3. If the object never moved, the last step counts.
    """
    moved = np.linalg.norm(positions_m - positions_m[0], axis=1) > moved_m
    step = max(int(moved.argmax()) - 1, 0) if moved.any() else len(moved) - 1
    return float(np.linalg.norm((estimates_m - positions_m)[step, :2]))


def find_cause(info: Mapping[str, Any], lifted: bool) -> str:
    """Why a scene failed, from the last `info` of the environment. Empty for a success."""
    if info["success"]:
        return ""
    if info["collisions"]:
        return "collision"
    if "not named" in info["failure"]:
        return "wrong object"
    if "tipped" in info["failure"] or "fell" in info["failure"]:
        return "tipped over or fell"
    if not info["failure"]:
        return "too fast"
    return "not placed" if lifted else "not picked up"


def measure_jerk(speeds_rad_s: np.ndarray, timestep_s: float) -> tuple[float, float]:
    """Joint jerk in rad/s3 from the joint speeds of every physics step (steps x joints).

    Returns the root mean square over all joints and the 99% quantile of the fastest joint. Nothing is
    smoothed: averaging the speeds hides the short jolts that make a policy look rough.
    """
    if len(speeds_rad_s) < 3:
        raise ValueError(f"needs at least 3 steps, got {len(speeds_rad_s)}")
    jerk = np.diff(speeds_rad_s, n=2, axis=0) / timestep_s**2
    return float(np.sqrt((jerk**2).mean())), float(np.quantile(np.abs(jerk).max(1), 0.99))


def run_scene(
    env: BenchEnv,
    policy: Policy,
    seed: int,
    task: str,
    mode: str = "some",
    scene: TaskScene | None = None,
    command: Command | None = None,
    told: Command | None = None,
) -> dict[str, Any]:
    """Run one scene to its end. Returns one row for the result table and the course of the scene.

    With `scene`, this scene is run, and `seed` and `mode` only appear in the row.
    With `command`, the scene is drawn for this command. The policy gets `told` instead, if it is given: what was
    understood of a sentence. The scene is always judged by its own command.
    """
    options = {"task": task, "mode": mode, "scene": scene, "command": command}
    observation, _ = env.reset(seed=seed, options=options)
    told = told or env.scene.command
    policy.start(told.task, told.kind, told.place)
    return _run(env, policy, observation, {"seed": seed, "mode": mode})


def go_on(env: BenchEnv, policy: Policy, command: Command, kinds: Mapping[str, str]) -> dict[str, Any]:
    """Run a command in the scene as it is now, see `BenchEnv.resume`. Returns the row of `run_scene` without a seed.

    Neither the robot nor the policy starts afresh: the policy remembers which slots it has filled.
    """
    observation, _ = env.resume(command, kinds)
    policy.start(command.task, command.kind, command.place, resume=True)
    row = _run(env, policy, observation, {})["row"]
    if row["success"]:
        policy.finish()
    return row


def _run(env: BenchEnv, policy: Policy, observation: Mapping[str, np.ndarray], about: Mapping[str, Any]) -> dict:
    """The loop of `run_scene` and `go_on`, after both know the command. `about` is added to the row."""
    command, robot, kinds = env.scene.command, env.robot, env.scene.kinds
    names = list(robot.objects)
    named = [i for i, name in enumerate(names) if name in kinds and command.kind in (None, kinds[name])]
    if policy.uses_exact_poses and command.task != "fetch":
        raise NotImplementedError("a policy with exact poses can only fetch")
    joints = [robot.data.joint(f"{name}_free") for name in robot.objects]
    course: dict[str, list[np.ndarray]] = {"actions": [], "arm_positions_rad": [], "finger_touch_n": [], "objects": []}
    lifted = np.zeros(len(joints), bool)
    terminated = truncated = False
    while not (terminated or truncated):
        poses = np.stack([joint.qpos for joint in joints])
        action = policy.act(observation, poses[named[0]] if policy.uses_exact_poses else None)
        course["actions"].append(action)
        course["arm_positions_rad"].append(observation["arm_positions_rad"])
        course["finger_touch_n"].append(observation["finger_touch_n"])
        course["objects"].append(poses)
        observation, _, terminated, truncated, info = env.step(action)
        lifted |= [joint.qpos[2] > LIFTED_M for joint in joints]
    placed = 0
    for number in named:
        kind = kinds[names[number]]
        place = env.layout.places[command.place or env.layout.homes[kind]]
        placed += place.contains(joints[number].qpos[:2])
    all_lifted = bool(lifted[named].any() if command.task == "fetch" else lifted[named].all())
    row = {
        **about,
        "task": command.task,
        "kind": command.kind or "",
        "place": command.place or "",
        "objects": len(robot.objects),
        "named": len(named),
        "placed": placed,
        "success": info["success"],
        "cause": find_cause(info, all_lifted),
        "details": "; ".join([*([info["failure"]] if info["failure"] else []), *info["collisions"]]),
        "steps": len(course["actions"]),
        "lifted": all_lifted,
        "unreachable": info["unreachable"],
        "speed_ratio": info["speed_ratio"],
    }
    return {"row": row, "course": {key: np.stack(values) for key, values in course.items()}}
