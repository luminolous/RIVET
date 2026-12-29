"""Record the classical controller and replay its actions through the environment.

The replay sees nothing: it only sends the recorded actions after the same reset. It therefore shows
whether ten actions per second are enough to describe what the controller did.
Run from any folder:
python scripts/test_replay.py [--task fetch|sort|tidy] [--objects some|all] [--count 50] [--seed 2000] [--jobs 8]
Without --task, the three tasks take turns.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from check_tasks import load_config
from rivet.data import DATA_CONFIG_NAMES, Recorder
from rivet.envs import BenchEnv
from rivet.sim import ARM_JOINTS
from rivet.tasks import MODES, TASKS

REQUIRED_SUCCESS_RATE = 0.95


def hand_positions(model, arm_positions_rad):
    """Position of `grasp_tcp` for each row of arm joint positions."""
    data = mujoco.MjData(model)
    joints = [model.joint(name).qposadr[0] for name in ARM_JOINTS]
    positions = []
    for arm in arm_positions_rad:
        data.qpos[joints] = arm
        mujoco.mj_kinematics(model, data)
        positions.append(data.site("grasp_tcp").xpos.copy())
    return np.array(positions)


def replay(job):
    """Record one command and replay it. The cameras are off, because only the actions matter here."""
    seed, task, mode = job
    configs = {name: load_config(name) for name in DATA_CONFIG_NAMES}
    env = BenchEnv({**configs, "observation": {"cameras": {}}})
    recording = Recorder(env, configs).record(seed, task, mode)
    result = {
        "seed": seed,
        "task": task,
        "moves": len(recording.demonstrations),
        "problems": recording.problems,
        "outcome": "not recorded",
    }
    if recording.problems:
        return result

    recorded = np.concatenate([d.observations["arm_positions_rad"] for d in recording.demonstrations])
    observation, info = env.reset(seed=seed, options={"task": task, "mode": mode})
    replayed = []
    for action in recording.actions:
        replayed.append(observation["arm_positions_rad"])
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    recorded = recorded[: len(replayed)]
    model = env.robot.model
    hand_error = np.linalg.norm(hand_positions(model, replayed) - hand_positions(model, recorded), axis=1)
    outcome = "success" if info["success"] else info["failure"] or "not done"
    if info["collisions"]:
        outcome = f"collision: {', '.join(info['collisions'])}"
    return result | {
        "outcome": outcome,
        "actions": len(recording.actions),
        "unreachable": info["unreachable"],
        "joint_error_deg": float(np.degrees(np.abs(np.array(replayed) - recorded).max())),
        "hand_error_mm": 1000 * float(hand_error.max()),
        "speed_ratio": info["speed_ratio"],
    }


def main():
    parser = argparse.ArgumentParser(description="Replay test for demonstrations")
    parser.add_argument("--task", choices=TASKS, help="default: all three in turn")
    parser.add_argument("--objects", choices=MODES, default="some", help="3 to 5 random objects, or all ten")
    parser.add_argument("--count", type=int, default=50, help="commands")
    parser.add_argument("--seed", type=int, default=2000, help="seed of the first command; the others follow")
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="processes")
    args = parser.parse_args()
    started = time.monotonic()
    tasks = [args.task] if args.task else TASKS
    jobs = [(args.seed + i, tasks[i % len(tasks)], args.objects) for i in range(args.count)]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(replay, jobs))

    replayed = [r for r in results if not r["problems"]]
    if not replayed:
        print("FAIL  nothing was recorded")
        return 1
    good = [r for r in replayed if r["outcome"] == "success"]
    print(
        f"{'task':<8}{'replayed':>10}{'moves':>8}{'unreachable':>13}{'hand error':>12}{'joint error':>13}"
        f"{'speed':>8}"
    )
    print(f"{'':<8}{'':>10}{'':>8}{'actions':>13}{'max mm':>12}{'max deg':>13}{'% lim':>8}")
    for task in tasks:
        rows = [r for r in replayed if r["task"] == task]
        if rows:
            wins = sum(r["outcome"] == "success" for r in rows)
            print(
                f"{task:<8}{f'{wins}/{len(rows)}':>10}{sum(r['moves'] for r in rows):>8}"
                f"{sum(r['unreachable'] for r in rows):>13}{max(r['hand_error_mm'] for r in rows):>12.1f}"
                f"{max(r['joint_error_deg'] for r in rows):>13.1f}{100 * max(r['speed_ratio'] for r in rows):>8.1f}"
            )
    for r in results:
        if r["problems"]:
            print(f"    seed {r['seed']}, {r['task']}: not recorded, {'; '.join(r['problems'])}")
        elif r["outcome"] != "success":
            print(f"    seed {r['seed']}, {r['task']}: {r['outcome']} ({r['unreachable']} unreachable)")
    passed = len(good) >= REQUIRED_SUCCESS_RATE * len(replayed)
    print(f"\n{'PASS' if passed else 'FAIL'}  {len(good)}/{len(replayed)} replays succeeded, goal 95%")
    print(f"finished in {time.monotonic() - started:.0f} s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
