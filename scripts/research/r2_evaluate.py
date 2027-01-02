"""Let a policy of study R2 solve its scenes in the runs O, C and N, and measure it on recorded moves.

Run from any folder, usually through r2_run.py:
python scripts/research/r2_evaluate.py --part main|check|check_joint_noise --name NAME [--jobs 7] [--trial]
Writes `scenes/` (`scenes.csv`, `course.npz`) to the folder of the policy, and for the main policies
`offline/offline.json`. It prints no result.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from evaluate_study import last_checkpoint, run_start
from offline_measures import partners
from r2_study import TrainingState, results, settings, unused_seeds, whole_folder, write_provenance
from r2_train import command_encoder, make_samples
from sight import WrongSight
from study import check_repository, load_config

from rivet.envs import CONFIG_NAMES, BenchEnv
from rivet.policy.evaluation import measure_jerk, run_scene
from rivet.policy.execution import Policy, load_eyes, load_model

_ready = None


class NotingSight(WrongSight):
    """A `WrongSight` that also notes how far off the policy's own reading was, before anything was added."""

    def start(self, *command):
        super().start(*command)
        self.course["estimate_error_m"] = []

    def act(self, observation, object_pose=None):
        if object_pose is not None and self._step <= self._correction["last_step"]:
            self.course["estimate_error_m"].append(0.0)
        return super().act(observation, object_pose)

    def _look(self, observation):
        known = super()._look(observation)
        if self._step <= self._correction["last_step"] + 1:  # `act` has already counted this step
            own = known["estimate"][:2] - self._offset
            self.course["estimate_error_m"].append(float(np.linalg.norm(own - self._true_position()[:2])))
        return known


def prepare(path):
    """Environment and policy of a checkpoint."""
    torch.set_num_threads(1)
    model, config, _ = load_model(path)
    configs = {name: load_config(name) for name in CONFIG_NAMES}
    eyes = None
    if config["exact_poses"]:
        configs["observation"] = {"cameras": {}}
    else:
        eyes = load_eyes(path, load_config("finder"), configs["observation"], configs["tasks"])
    env = BenchEnv(configs)
    policy = Policy(model, config, command_encoder(), eyes=eyes)

    def true_position():
        command = env.scene.command
        name = next(name for name, kind in env.scene.kinds.items() if kind == command.kind)
        return env.robot.object_pose(name)[0]

    return env, NotingSight(policy, settings(), configs["tasks"]["scenes"], true_position)


def run_one(job):
    """One run of one scene: its row, and the course of the first steps."""
    global _ready
    path, seed, run, full, last_step = job
    if _ready is None:
        _ready = prepare(path)
    env, sight = _ready
    sight.prepare(seed, run, 0.0)
    row = {"run": run, "seed": seed, "full": full}
    if full:
        speeds = []
        env.on_step = lambda: speeds.append(env.robot.arm_speeds_rad_s)
        result = run_scene(env, sight, seed, "fetch")["row"]
        env.on_step = None
        keys = ("kind", "success", "cause", "details", "steps", "lifted", "unreachable", "speed_ratio")
        row |= {key: result[key] for key in keys}
        row["jerk_rms"], row["jerk_99"] = measure_jerk(np.stack(speeds), env.robot.model.opt.timestep)
    else:
        row |= run_start(env, sight, seed, last_step)
    course = {key: np.array(values) for key, values in sight.course.items()}
    row["recorded_steps"] = len(course["hand_m"])
    # A scene that ended early keeps its last values.
    missing = last_step + 1 - row["recorded_steps"]
    course = {key: np.concatenate([v, np.repeat(v[-1:], missing, 0)]) for key, v in course.items()}
    return row, {**course, "direction": sight.direction}


def evaluate(path, folder, entry, seeds, jobs):
    """Run all scenes of a set. `entry` is one of `scene_sets`."""
    last_step = settings()["correction"]["last_step"]
    work = [(path, s, run, length == "full", last_step) for run, length in entry["runs"].items() for s in seeds]
    with ProcessPoolExecutor(jobs) as pool:
        found = list(pool.map(run_one, work, chunksize=4))
    columns = list(dict.fromkeys(key for row, _ in found for key in row))
    with (folder / "scenes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(row for row, _ in found)
    arrays = {"seeds": np.array(seeds)}
    for number, run in enumerate(entry["runs"]):
        part = [course for _, course in found[number * len(seeds) : (number + 1) * len(seeds)]]
        arrays |= {f"{run}/{key}": np.stack([course[key] for course in part]) for key in part[0]}
    np.savez_compressed(folder / "course.npz", **arrays)


def moments(samples, step):
    """The same step of every move that is used, as one batch."""
    lengths = [samples._data.length(episode) for episode in range(len(samples.infos))]
    wanted = np.cumsum([0, *lengths[:-1]]) + step
    places = np.searchsorted(samples._indices, wanted)
    used = [int(p) for p, w in zip(places, wanted) if p < len(samples._indices) and samples._indices[p] == w]
    return torch.utils.data.default_collate([samples[p] for p in used])


def measure(model, batch, offline):
    """Target error, and the share of a swapped place that the target follows. As in R1, without an added error."""
    ahead = offline["ahead"]
    reading = "object_pose" if model.uses_exact_poses else "estimate"

    def target(values):
        return model.predict(values)[:, ahead, :3]

    own = target(batch)
    partner = partners(batch[reading][:, :2], offline["min_swap_m"])
    moved = (batch[reading][partner] - batch[reading])[:, :2]
    other = {name: batch[name][partner] for name in (reading, "symmetry") if name in batch}
    followed = ((target({**batch, **other}) - own)[:, :2] * moved).sum() / (moved**2).sum()
    error = (own - batch["actions"][:, ahead, :3]).norm(dim=-1).median()
    return {"moves": len(own), "target_error_mm": 1000 * float(error), "swap_followed": float(followed)}


def measure_offline(path, recordings, estimates):
    model, config, _ = load_model(path)
    samples, offline = make_samples(recordings, config, estimates), settings()["offline"]
    return {f"step_{step}": measure(model, moments(samples, step), offline) for step in offline["steps"]}


def evaluate_policy(run, args):
    """Do what is still missing for one policy."""
    sets = settings()["scene_sets"]
    path = last_checkpoint(run)
    if not (run / "scenes").exists():
        # Trials must not look at the scenes of a check or a result.
        entry = sets["trial" if args.trial else "main" if args.part == "main" else "check"]
        with whole_folder(run / "scenes") as folder:
            evaluate(path, folder, entry, unused_seeds(entry), args.jobs)
            write_provenance(folder, [path])
    if args.part == "main" and not (run / "offline").exists():
        files = [results("recordings", trial=args.trial) / "moves.h5"]
        files.append(results("estimates", trial=args.trial) / "recordings.npz")
        with whole_folder(run / "offline") as folder:
            found = measure_offline(path, *files)
            (folder / "offline.json").write_text(json.dumps(found, indent=2), encoding="utf-8")
            write_provenance(folder, [path, *files])


def main():
    parser = argparse.ArgumentParser(description="Evaluate a policy of study R2")
    parser.add_argument("--part", choices=("main", "check", "check_joint_noise"), default="main")
    parser.add_argument("--name", required=True, help="folder of the policy")
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    check_repository(args.trial)
    run = results(args.part, args.name, trial=args.trial)
    state = TrainingState(run)
    if state.read() != "finished":
        raise SystemExit(f"the training of {args.name} is not finished")
    with state.held():
        evaluate_policy(run, args)
    print(f"{args.name} is evaluated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
