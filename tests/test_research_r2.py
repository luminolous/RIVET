"""Study R2: its config, its trainings and how they may break, its readings, and its rules on made-up numbers."""

import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy.stats")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "research"
sys.path.insert(0, str(SCRIPTS))

import r2_analyse as analysis
import r2_check
import r2_data
import r2_evaluate
import r2_run
import r2_study as rules
import r2_train
import study as first_study
from analyse_stage_a import interval
from offline_measures import measure as first_measure
from r2_study import TrainingState
from test_research import ENCODER, KINEMATICS, SPEEDS, made_up_move, make_policy

from rivet.data import DemonstrationDataset, EpisodeWriter
from rivet.policy.execution import load_eyes, load_model
from rivet.policy.images import ObjectFinder
from rivet.policy.samples import PolicySamples

WHOLE = rules.settings()
LIMIT = WHOLE["analysis"]["relevant_response"]
SYMMETRY = rules.load_config("finder")["symmetry"]


# The plan and its config


def test_the_config_says_what_the_plan_says():
    assert WHOLE["seeds"] == [10, 11, 12, 13, 14, 15, 16]
    assert len(rules.main_policies()) == len(set(rules.main_policies())) == 28
    sets = WHOLE["scene_sets"]
    assert rules.unused_seeds(sets["main"]) == range(2072000, 2072200)
    assert rules.unused_seeds(sets["check"]) == range(2072200, 2072300)
    assert rules.unused_seeds(WHOLE["recordings"]) == range(2073000, 2073100)
    assert sets["main"]["runs"] == {"O": "full", "C": "full", "N": "short"}
    checks, limits = WHOLE["checks"], WHOLE["analysis"]
    assert (checks["technical_seed"], checks["fallback_joint_noise_rad"], checks["solved"]) == (101, 0.02, 0.4)
    assert (checks["moving_share"], checks["far_share"], checks["reach"], checks["same_before_m"]) == (0.9, 0.9, 0.6, 0.0005)
    assert (limits["relevant_response"], limits["relevant_points"]) == (0.15, 10)
    assert (limits["interval"], limits["single_interval"], limits["success_interval"]) == (0.95, 0.975, 0.9875)
    first = first_study.study()
    for name in ("sight", "correction", "offline"):
        assert WHOLE[name] == first[name]


def test_the_training_is_that_of_r1_and_of_small_noconf():
    old = first_study.policy_config(0.0, True, 10)
    new = rules.policy_config("exact", True, 10)
    assert new == old
    finders = rules.policy_config("finders", True, 0, 0.02)
    path = rules.REPOSITORY / "outputs" / "runs" / "small_noconf_speed" / "run.json"
    if not path.exists():
        pytest.skip("the runs of M5 are not here")
    released = json.loads(path.read_text(encoding="utf-8"))["config"]
    del released["evaluation"], released["training"]["save_every"], finders["training"]["save_every"]
    assert finders == released


@pytest.mark.parametrize(("sight", "noise"), list(product(rules.SIGHTS, (0.0, 0.02))))
def test_only_the_speeds_differ_within_a_pair(sight, noise):
    first, second = (rules.policy_config(sight, speeds, 12, noise) for speeds in (False, True))
    assert (first.pop("use_speeds"), second.pop("use_speeds")) == (False, True)
    assert first == second
    assert first["training"]["joint_noise_rad"] == noise and first["training"]["seed"] == 12


def test_used_scenes_are_refused():
    first = first_study.study()
    used = [*first["scene_sets"].values(), first["recordings"]]
    for entry in used:
        if entry["first_seed"] != WHOLE["scene_sets"]["trial"]["first_seed"]:
            with pytest.raises(ValueError, match="overlap"):
                rules.unused_seeds(entry)
    for seed in (3091000, 3091999, 2050000, 2070000, 2071099):
        with pytest.raises(ValueError, match="overlap"):
            rules.unused_seeds({"first_seed": seed, "count": 1})
    assert len(rules.unused_seeds(WHOLE["scene_sets"]["trial"])) == 10
    mine = [set(rules.unused_seeds(e)) for e in (*WHOLE["scene_sets"].values(), WHOLE["recordings"])]
    assert len(set.union(*mine)) == sum(map(len, mine))


def test_results_stay_in_their_folder():
    assert rules.results("main", "x") == rules.REPOSITORY / "outputs" / "research" / "r2" / "main" / "x"
    assert rules.results("main", trial=True).parent.name == "trial"
    with pytest.raises(ValueError, match="outside"):
        rules.results("..", "r1")


def test_the_settings_of_r1_did_not_change():
    assert first_study.study()["folder"] == "outputs/research/r1"
    assert "r2" not in (SCRIPTS / "analyse_stage_a.py").read_text(encoding="utf-8")


# Trainings


def small(config, steps=3):
    config["model"].update(width=32, heads=2, encoder_layers=1, decoder_layers=1)
    config["training"].update(
        steps=steps, batch_size=16, warmup_steps=1, log_every=1, validate_every=steps, save_every=steps
    )
    return config


@pytest.fixture(scope="module")
def moves_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("moves") / "moves.h5"
    with EpisodeWriter(path, {}) as writer:
        for seed in range(12):
            writer.add(seed, {"problem": ""}, [made_up_move(seed)])
    return path


@pytest.fixture(scope="module")
def estimates(moves_file):
    """What finders might have seen: the exact place, a little off. One move followed another object."""
    data = DemonstrationDataset(moves_file, 1, exact_poses=True, cameras=())
    found = {}
    for number, name in enumerate(data.names):
        place = data._poses[number][:, 0, :3]
        rows = np.concatenate([place + 0.002, np.ones((len(place), 1)), np.zeros((len(place), 1)), np.ones((len(place), 2))], 1)
        found[name] = {"estimates": rows.astype(np.float32), "slot": np.zeros(3), "follows_recording": number != 4}
    return found


def finder_states():
    channels = [8, 8, 8, 8]
    state = ObjectFinder(list(SYMMETRY), channels).state_dict()
    return {c: {"kinds": tuple(SYMMETRY), "channels": channels, "model": state} for c in ("wrist_cam", "overhead_cam")}


def make_trainer(sight, speeds, folder, moves_file, estimates, monkeypatch, noise=0.0, seed=10):
    monkeypatch.setattr(r2_train, "load_moves", lambda _: estimates)
    monkeypatch.setattr(r2_train, "finder_states", finder_states)
    config = small(rules.policy_config(sight, speeds, seed, noise))
    samples = r2_train.make_samples(moves_file, config, "made up")
    return r2_train.make_trainer(folder, config, samples, samples)


@pytest.mark.parametrize(("sight", "noise"), list(product(rules.SIGHTS, (0.0, 0.02))))
def test_a_pair_gets_the_same_batches_noise_and_readings(moves_file, estimates, tmp_path, monkeypatch, sight, noise):
    seen = []
    for speeds in (False, True):
        trainer = make_trainer(sight, speeds, tmp_path / str(speeds), moves_file, estimates, monkeypatch, noise)
        batches, loss = [], trainer.model.loss

        def noted(batch, loss=loss, batches=batches):
            batches.append(batch)
            return loss(batch)

        monkeypatch.setattr(trainer.model, "loss", noted)
        trainer.run()
        seen.append((batches, trainer))
    (first, one), (second, other) = seen
    assert len(first) == len(second) == 3
    for a, b in zip(first, second):
        assert a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)
    assert not torch.equal(first[0]["hand_position"], first[1]["hand_position"])
    assert torch.equal(one.model.action_mean, other.model.action_mean)
    assert sum(p.numel() for p in other.model.parameters()) - sum(p.numel() for p in one.model.parameters()) == 13 * 32


@pytest.mark.parametrize("speeds", [False, True])
def test_a_finder_policy_never_gets_exact_poses_and_keeps_its_finders(moves_file, estimates, tmp_path, monkeypatch, speeds):
    trainer = make_trainer("finders", speeds, tmp_path / "run", moves_file, estimates, monkeypatch)
    batch = next(trainer._batches())
    assert "object_pose" not in batch and "estimate" in batch
    trainer.run()
    path = r2_evaluate.last_checkpoint(tmp_path / "run")
    model, config, step = load_model(path)
    assert step == 3 and not model.uses_exact_poses and config["use_speeds"] is speeds
    configs = [rules.load_config(name) for name in ("finder", "observation", "tasks")]
    assert set(load_eyes(path, *configs)._finders) == {"wrist_cam", "overhead_cam"}
    before = model.predict(batch)
    assert torch.equal(model.predict({**batch, "object_pose": torch.randn(16, 7)}), before)
    state = batch["state"].clone()
    state[:, SPEEDS] += 1
    assert torch.equal(model.predict({**batch, "state": state}), before) is not speeds


def test_moves_that_led_elsewhere_are_left_out(moves_file, estimates, tmp_path, monkeypatch):
    monkeypatch.setattr(r2_train, "load_moves", lambda _: estimates)
    samples = r2_train.make_samples(moves_file, rules.policy_config("finders", True, 10), "made up")
    assert isinstance(samples, PolicySamples) and samples.left_out == 1
    for step in (0, 7):
        batch = r2_evaluate.moments(samples, step)
        names = [n for i, n in enumerate(samples._data.names) if i != 4]
        assert torch.allclose(batch["estimate"], torch.tensor(np.stack([estimates[n]["estimates"][step] for n in names])))
        assert torch.equal(batch["weight"], torch.full((11,), 3.0))


def test_a_training_is_never_overwritten(moves_file, estimates, tmp_path, monkeypatch):
    (tmp_path / "run").mkdir()
    for sight in rules.SIGHTS:
        with pytest.raises(SystemExit, match="never continued"):
            make_trainer(sight, True, tmp_path / "run", moves_file, estimates, monkeypatch)


# Trainings that fail or are broken off


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "r2" / "main" / "exact_speeds_seed_10"


def begin_and(folder, ending):
    """A process that begins a training, writes a file and then does `ending`."""
    code = (
        f"import sys, os, time; sys.path.insert(0, {str(SCRIPTS)!r}); from pathlib import Path\n"
        f"from r2_study import TrainingState\nfolder = Path({str(folder)!r})\n"
        "with TrainingState(folder).running():\n"
        "    folder.mkdir(parents=True); (folder / 'half.txt').write_text('half')\n"
        f"    print('begun', flush=True)\n    {ending}\n"
    )
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert process.stdout.readline().strip() == "begun"
    return process


def test_a_training_broken_off_from_outside_starts_again_and_does_not_count(folder):
    for number in (1, 2, 3):
        process = begin_and(folder, "time.sleep(600)")
        state = TrainingState(folder)
        with pytest.raises(SystemExit, match="running in another process"):
            state.settle()
        process.kill()  # as when the laptop is switched off: no time to write anything
        state.note_exit(process.wait())
        process.stdout.close()
        assert state.read() == "running"
        assert state.settle() is True
        assert state.read() == "new" and not folder.exists()
        aside = folder.with_name(f"{folder.name}_interrupted_{number}")
        assert (aside / "half.txt").read_text() == "half"
        assert len(state.broken("interrupted")) == number and not state.broken("failed")


def test_a_restart_of_the_laptop_is_recognised_without_an_exit_code(folder):
    process = begin_and(folder, "time.sleep(600)")
    process.kill()
    process.wait()
    process.stdout.close()
    assert TrainingState(folder).settle() is True
    assert [row["kind"] for row in TrainingState(folder).broken()] == ["interrupted"]


def test_ctrl_c_is_no_failure(folder):
    state = TrainingState(folder)
    with pytest.raises(KeyboardInterrupt), state.running():
        raise KeyboardInterrupt
    assert state.settle() is True and not state.broken("failed")


@pytest.mark.parametrize("code", [0xC0000005, 0xC0000409, 3])
def test_a_crash_of_the_program_counts(folder, code):
    process = begin_and(folder, "time.sleep(600)")
    process.kill()
    process.wait()
    process.stdout.close()
    state = TrainingState(folder)
    state.note_exit(code)
    assert state.read() == "failed"
    assert state.settle() is True
    assert hex(code) in state.broken("failed")[0]["reason"]


def test_a_real_crash_has_an_exit_code_that_counts(folder):
    process = begin_and(folder, "import ctypes; ctypes.string_at(0)" if sys.platform != "win32" else "os.abort()")
    code = process.wait()
    process.stdout.close()
    TrainingState(folder).note_exit(code)
    assert TrainingState(folder).read() == "failed"


def test_a_second_failure_stops_and_nothing_is_deleted(folder):
    state = TrainingState(folder)
    for number in (1, 2):
        with pytest.raises(RuntimeError), state.running():
            folder.mkdir(parents=True)
            (folder / "half.txt").write_text(str(number))
            raise RuntimeError("the loss is not finite at step 7")
        assert state.read() == "failed"
        if number == 1:
            assert state.settle() is True
    with pytest.raises(SystemExit, match="failed 2 times"):
        state.settle()
    assert [(folder.with_name(f"{folder.name}_failed_{n}") / "half.txt").read_text() for n in (1, 2)] == ["1", "2"]
    assert "not finite" in state.broken("failed")[1]["reason"]


def test_interruptions_between_failures_do_not_count(folder):
    state = TrainingState(folder)
    with pytest.raises(RuntimeError), state.running():
        raise RuntimeError
    assert state.settle()
    for _ in range(4):
        with pytest.raises(KeyboardInterrupt), state.running():
            raise KeyboardInterrupt
        assert state.settle()
    with state.running():
        folder.mkdir(parents=True)
    assert state.read() == "finished" and state.settle() is False
    assert folder.exists() and len(state.broken()) == 5


def test_a_loss_that_is_not_finite_counts_as_a_failure(moves_file, estimates, folder, monkeypatch):
    state = TrainingState(folder)
    with pytest.raises(RuntimeError, match="not finite"), state.running():
        trainer = make_trainer("exact", True, folder, moves_file, estimates, monkeypatch)
        monkeypatch.setattr(trainer.model, "loss", lambda batch: torch.tensor(float("nan"), requires_grad=True))
        trainer.run()
    assert state.read() == "failed" and folder.exists()


def test_a_folder_without_a_state_is_not_touched(folder):
    folder.mkdir(parents=True)
    with pytest.raises(SystemExit, match="nothing is noted"):
        TrainingState(folder).settle()
    assert folder.exists()


def test_a_failure_is_never_counted_twice(folder, monkeypatch):
    state = TrainingState(folder)
    with pytest.raises(RuntimeError), state.running():
        raise RuntimeError
    content = state._file.read_text()
    state.settle()
    state._file.write_text(content)  # the laptop went off after the note and before this file was removed
    assert state.settle() is True and len(state.broken("failed")) == 1


@pytest.mark.parametrize("damage", ["", "\0" * 60, '{"state": "run'])
def test_a_damaged_state_counts_as_an_interruption(folder, damage):
    state = TrainingState(folder)
    with pytest.raises(KeyboardInterrupt), state.running():
        folder.mkdir(parents=True)
        raise KeyboardInterrupt
    state._file.write_text(damage)
    assert state.settle() is True and not folder.exists()
    assert [row["kind"] for row in state.broken()] == ["interrupted"]


def test_a_finished_training_is_not_begun_again(folder):
    state = TrainingState(folder)
    with state.running():
        pass
    with pytest.raises(SystemExit, match="begun by another"), state.running():
        raise AssertionError
    assert state.read() == "finished"


class FakeProcess:
    def __init__(self, code):
        self.poll = self.wait = lambda: code


def drive(monkeypatch, tmp_path, endings):
    """Run `train_together` for one pair. `endings` tells for each policy how its trainings end, one after the other."""
    monkeypatch.setattr(r2_run, "results", lambda *parts, **_: (tmp_path / "r2").joinpath(*parts))
    begun = []

    def start(script, *arguments, log):
        speeds = "--speeds" in arguments
        name = rules.run_name("exact", speeds, 10)
        begun.append(name)
        state = TrainingState(tmp_path / "r2" / "main" / name)
        assert state.read() == "new"  # the driver has settled what was broken
        ending = endings[speeds].pop(0)
        if ending == "ends":
            with state.running():
                pass
            return FakeProcess(0)
        if ending == "never began":
            return FakeProcess(1)
        if ending == "error":
            with pytest.raises(RuntimeError), state.running():
                raise RuntimeError
            return FakeProcess(1)
        state._write("running")
        return FakeProcess({"crash": 0xC0000005, "killed": 1}[ending])

    monkeypatch.setattr(r2_run, "start", start)
    r2_run.train_together("main", [("exact", False, 10), ("exact", True, 10)], 0.0, 6)
    return begun


@pytest.mark.parametrize("failure", ["crash", "error"])
def test_the_driver_repeats_a_failure_once(monkeypatch, tmp_path, failure):
    begun = drive(monkeypatch, tmp_path, {False: ["ends"], True: [failure, "ends"]})
    assert [name.count("no_speeds") for name in begun] == [1, 0, 0]
    again = tmp_path / "again"
    with pytest.raises(SystemExit, match="failed 2 times"):
        drive(monkeypatch, again, {False: ["ends"], True: [failure, failure, "ends"]})
    noted = rules.read_broken_trainings(again / "r2" / "states" / "broken_trainings.csv")
    assert [row["kind"] for row in noted] == ["failed", "failed"]  # the second one too
    with pytest.raises(SystemExit, match="failed 2 times"):
        drive(monkeypatch, again, {False: [], True: ["ends"]})


def test_the_driver_does_not_repeat_what_cannot_begin(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="did not end by itself"):
        drive(monkeypatch, tmp_path, {False: ["ends"], True: ["error", "never began"]})
    with pytest.raises(SystemExit, match="did not end by itself"):
        drive(monkeypatch, tmp_path / "again", {False: ["never began"], True: ["ends"]})


def test_a_crash_is_noted_before_the_other_training_ends(monkeypatch, tmp_path):
    monkeypatch.setattr(r2_run, "WAIT_S", 0)
    monkeypatch.setattr(r2_run, "results", lambda *parts, **_: (tmp_path / "r2").joinpath(*parts))
    crashed, slow = (TrainingState(tmp_path / "r2" / "main" / rules.run_name("exact", s, 10)) for s in (True, False))

    class Slow:
        def poll(self):
            # Ends only once the crash of the other one is noted.
            return 1 if crashed.read() == "failed" else None

    def start(script, *arguments, log):
        fast = "--speeds" in arguments
        (crashed if fast else slow)._write("running")
        return FakeProcess(0xC0000005) if fast else Slow()

    monkeypatch.setattr(r2_run, "start", start)
    with pytest.raises(SystemExit, match="did not end by itself"):
        r2_run.train_together("main", [("exact", False, 10), ("exact", True, 10)], 0.0, 6)


def test_the_driver_stops_if_something_outside_ended_a_training_and_goes_on_later(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="start this command again"):
        drive(monkeypatch, tmp_path, {False: ["ends"], True: ["killed"]})
    assert len(drive(monkeypatch, tmp_path, {False: [], True: ["ends"]})) == 1
    state = TrainingState(tmp_path / "r2" / "main" / rules.run_name("exact", True, 10))
    assert state.read() == "finished" and not state.broken("failed") and len(state.broken("interrupted")) == 1


# The runs


class LookingPolicy:
    """Notes what it reads. Takes the place of a policy with or without finders."""

    def __init__(self, estimate=None):
        self.uses_exact_poses = estimate is None
        self.read = []
        if estimate is not None:
            policy = self

            class Eyes:
                def look(self, observation):
                    return {"estimate": np.array([*estimate, 0, 1, 0, 1, 1], float)}

            self._eyes = Eyes()
            self._look = lambda observation: policy._eyes.look(observation)["estimate"]

    def start(self, *command):
        pass

    def act(self, observation, pose=None):
        self.read.append(np.array((pose if pose is not None else self._look(observation))[:2], float))
        return np.zeros(15)


@pytest.mark.parametrize("sight", rules.SIGHTS)
def test_o_adds_nothing_and_c_improves_by_40_mm_at_step_5(sight):
    true = np.array([0.0, 0.45, 0.02])
    own = true[:2] + [0.003, 0.004] if sight == "finders" else true[:2]
    observation = {"arm_positions_rad": np.zeros(7), "arm_speeds_rad_s": np.zeros(7)}
    assert np.linalg.norm(KINEMATICS.pose(np.zeros(7))[0] - true) > 0.12
    readings = {}
    for run in "OCN":
        policy = LookingPolicy(None if sight == "exact" else own)
        seen = r2_evaluate.NotingSight(policy, WHOLE, rules.load_config("tasks")["scenes"], lambda: true)
        seen.prepare(2079000, run, 0.0)
        seen.start("fetch", "nut", "hand_over_zone")
        for _ in range(20):
            seen.act(observation, np.array([*true, 1, 0, 0, 0]) if sight == "exact" else None)
        readings[run] = np.array(policy.read)
        errors = seen.course["estimate_error_m"]
        assert len(errors) == len(seen.course["hand_m"]) == 15
        assert np.allclose(errors, 0.005 if sight == "finders" else 0)
    assert np.allclose(readings["O"], own)
    assert np.allclose(np.linalg.norm(readings["N"] - own, axis=1), 0.04)
    assert np.allclose(readings["C"][:5], readings["N"][:5]) and np.allclose(readings["C"][5:], own)


def test_the_offline_measures_are_those_of_r1(moves_file):
    config = small(rules.policy_config("exact", True, 10))
    samples = r2_train.make_samples(moves_file, config)
    batch = r2_evaluate.moments(samples, 0)
    model = make_policy()._model
    offline = {**WHOLE["offline"], "min_swap_m": 0.05}
    mine = r2_evaluate.measure(model, batch, offline)
    first = first_measure(model, batch, torch.zeros(len(batch["state"]), 2), 0.0, {**WHOLE, "offline": offline})
    assert mine == {key: first[key] for key in mine}


def test_evaluation_workers_read_the_config_of_r2():
    with ProcessPoolExecutor(1) as pool:
        assert pool.submit(rules.settings).result() == WHOLE
    assert ENCODER.size == r2_train.command_encoder().size
    text = (SCRIPTS / "r2_evaluate.py").read_text(encoding="utf-8")
    assert "from study import check_repository, load_config\n" in text  # not the settings of R1


# The technical check


def instrument(**changes):
    values = {"1 same": 0.0, "2 motion": 0.97, "3 far": 0.97, "4 reach": 0.8, "5 error": 1.0} | changes
    return {name: {"value": v, "met": changes.get(name) is None and name[0] != "5"} for name, v in values.items()}


def test_the_verdict_tells_which_point_failed_but_not_for_whom():
    policies = [("finders", False), ("finders", True)]
    verdicts = [
        r2_check.judge({p: 0.5 for p in policies}, {p: instrument(**({"3 far": 0.5} if p[1] is who else {})) for p in policies}, 0.4, False)
        for who in (False, True)
    ]
    assert verdicts[0] == verdicts[1]
    assert [name for name, met in verdicts[0]["sights"]["finders"].items() if not met] == ["3 far"]


def test_the_technical_check_decides_by_the_rules():
    def decide(solved, fallback=False, **faults):
        policies = [("finders", False), ("finders", True)]
        points = {policies[0]: instrument(), policies[1]: instrument(**faults)}
        return r2_check.judge(dict(zip(policies, solved)), points, 0.4, fallback)["next"]

    assert decide((0.4, 0.1)) == decide((0.1, 0.4)) == "go on"
    assert decide((0.39, 0.39)) == "check again with a joint error"
    assert decide((0.39, 0.39), fallback=True) == "stop"
    for fault in ("1 same", "2 motion", "3 far", "4 reach"):
        assert decide((0.9, 0.9), **{fault: 0.5}) == decide((0.1, 0.1), **{fault: 0.5}) == "stop"


def test_the_second_check_needs_both_kinds_of_sight():
    policies = rules.check_policies(0.02)
    assert len(policies) == 4 and rules.check_policies(0.0) == [("finders", False, 101), ("finders", True, 101)]
    points = {p[:2]: instrument() for p in policies}
    solved = {p[:2]: 0.5 for p in policies}
    assert r2_check.judge(solved, points, 0.4, True)["next"] == "go on"
    solved |= {("exact", False): 0.3, ("exact", True): 0.3}
    assert r2_check.judge(solved, points, 0.4, True)["next"] == "stop"


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [("go on", None, 0.0), ("check again with a joint error", "go on", 0.02), ("stop", None, None),
     ("check again with a joint error", "stop", None), ("check again with a joint error", None, None), (None, None, None)],
)  # fmt: skip
def test_the_joint_error_follows_from_the_check(tmp_path, monkeypatch, first, second, expected):
    monkeypatch.setattr(rules, "results", lambda *parts, **_: tmp_path.joinpath(*parts))
    for part, decision in (("check", first), ("check_joint_noise", second)):
        if decision:
            (tmp_path / part / "verdict").mkdir(parents=True)
            (tmp_path / part / "verdict" / "verdict.json").write_text(json.dumps({"next": decision}))
    if expected is None:
        with pytest.raises(SystemExit):
            rules.decided_joint_noise()
    else:
        assert rules.decided_joint_noise() == expected


# Nobody sees a result too early


def test_a_training_prints_no_loss(moves_file, estimates, tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(r2_train, "check_repository", lambda trial: None)
    monkeypatch.setattr(r2_train, "results", lambda *parts, **_: (tmp_path / "r2").joinpath(*parts))
    monkeypatch.setattr(r2_train, "DATA", moves_file.parent)
    monkeypatch.setattr(r2_train, "write_provenance", lambda *_, **__: None)
    monkeypatch.setattr(r2_train, "make_samples", lambda *_: None)

    class Loud:
        def run(self):
            print("step 3 validation 0.0123")

    monkeypatch.setattr(r2_train, "make_trainer", lambda *_: Loud())
    monkeypatch.setattr(sys, "argv", ["r2_train.py", "--sight", "exact", "--seed", "10", "--trial", "--steps", "3"])
    threads = torch.get_num_threads()
    assert r2_train.main() == 0
    torch.set_num_threads(threads)
    shown = capfd.readouterr()
    assert shown.out == "exact_no_speeds_seed_10 is trained\n" and "0.0123" not in shown.err
    assert "0.0123" in next((tmp_path / "r2" / "logs").glob("*.txt")).read_text()


def test_an_evaluation_prints_no_success(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(r2_evaluate, "check_repository", lambda trial: None)
    monkeypatch.setattr(r2_evaluate, "results", lambda *parts, **_: (tmp_path / "r2").joinpath(*parts))
    monkeypatch.setattr(r2_evaluate, "write_provenance", lambda *_, **__: None)
    monkeypatch.setattr(r2_evaluate, "measure_offline", lambda *_: {"step_0": {"target_error_mm": 12.3}})
    row = {"run": "O", "seed": 1, "success": True}
    monkeypatch.setattr(r2_evaluate, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(r2_evaluate, "run_one", lambda job: ({**row, "seed": job[1]}, {"hand_m": np.zeros((15, 3))}))
    run = tmp_path / "r2" / "main" / "x"
    with TrainingState(run).running():
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints" / "step_000003.pt").touch()
    monkeypatch.setattr(sys, "argv", ["r2_evaluate.py", "--name", "x"])
    assert r2_evaluate.main() == 0
    assert capfd.readouterr().out == "x is evaluated\n"
    lines = (run / "scenes" / "scenes.csv").read_text().splitlines()
    assert len(lines) == 601 and (run / "offline" / "offline.json").exists()
    assert r2_evaluate.main() == 0  # nothing is done twice


class FakePool:
    def __init__(self, jobs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def map(self, function, work, chunksize=1):
        return map(function, work)


def test_no_two_processes_evaluate_one_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(r2_evaluate, "check_repository", lambda trial: None)
    monkeypatch.setattr(r2_evaluate, "results", lambda *parts, **_: (tmp_path / "r2").joinpath(*parts))
    monkeypatch.setattr(rules, "LOCK_TRIES", 1)
    state = TrainingState(tmp_path / "r2" / "main" / "x")
    with state.running():
        pass
    monkeypatch.setattr(sys, "argv", ["r2_evaluate.py", "--name", "x"])
    with state.held(), pytest.raises(SystemExit, match="running in another process"):
        r2_evaluate.main()


@pytest.fixture
def driver(tmp_path, monkeypatch):
    """`r2_run.main` with everything slow replaced. Returns what it did, and what the checks will say."""
    done, verdicts = [], []
    root = tmp_path / "r2"
    for module in (r2_run, rules):
        monkeypatch.setattr(module, "results", lambda *parts, **_: root.joinpath(*parts))
    for name in ("recordings", "estimates"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(r2_run, "check_repository", lambda trial: None)
    monkeypatch.setattr(r2_run, "train_together", lambda part, pair, noise, threads: done.append(("train", part, noise, pair)))
    monkeypatch.setattr(r2_run, "evaluate_together", lambda part, pair, noise: done.append(("evaluate", part, noise, pair)))

    def judge(command, check):
        part = "check_joint_noise" if "--joint-noise" in command else "check"
        done.append(("judge", part, None, None))
        (root / part / "verdict").mkdir(parents=True)
        (root / part / "verdict" / "verdict.json").write_text(json.dumps({"next": verdicts.pop(0)}))

    monkeypatch.setattr(r2_run.subprocess, "run", judge)

    def run(stage):
        monkeypatch.setattr(sys, "argv", ["r2_run.py", "--stage", stage])
        done.clear()
        r2_run.main()
        return list(done)

    return run, verdicts


def test_the_order_of_all_runs_without_fallback(driver):
    run, verdicts = driver
    with pytest.raises(SystemExit, match="technical check"):
        run("main")
    verdicts.append("go on")
    assert [(what, part, noise) for what, part, noise, _ in run("check")] == [
        ("train", "check", 0.0), ("evaluate", "check", 0.0), ("judge", "check", None)
    ]  # fmt: skip
    assert run("check") == []
    steps = run("main")
    assert [what for what, *_ in steps] == ["train"] * 14 + ["evaluate"] * 14  # no evaluation before all trainings
    assert {(part, noise) for _, part, noise, _ in steps} == {("main", 0.0)}
    for *_, (first, second) in steps:
        assert first[0] == second[0] and first[2] == second[2] and (first[1], second[1]) == (False, True)


def test_the_fallback_from_the_check_to_the_main_trainings(driver):
    run, verdicts = driver
    verdicts += ["check again with a joint error", "go on"]
    steps = run("check")
    assert [what for what, *_ in steps] == ["train", "evaluate", "judge", "train", "train", "evaluate", "evaluate", "judge"]
    assert {noise for what, part, noise, _ in steps if part == "check_joint_noise" and what != "judge"} == {0.02}
    assert {noise for _, _, noise, _ in run("main")} == {0.02}


@pytest.mark.parametrize("answers", [["stop"], ["check again with a joint error", "stop"]])
def test_nothing_is_trained_after_a_failed_check(driver, answers):
    run, verdicts = driver
    verdicts += answers
    run("check")
    with pytest.raises(SystemExit, match="stopped the study"):
        run("main")


def test_missing_data_stops_before_any_training(tmp_path, monkeypatch):
    monkeypatch.setattr(r2_run, "check_repository", lambda trial: None)
    monkeypatch.setattr(r2_run, "results", lambda *parts, **_: tmp_path.joinpath(*parts))
    monkeypatch.setattr(sys, "argv", ["r2_run.py", "--stage", "check"])
    with pytest.raises(SystemExit, match=r"r2_data\.py first"):
        r2_run.main()


def test_wrong_data_is_no_failure_of_a_training(tmp_path, monkeypatch):
    monkeypatch.setattr(r2_train, "check_repository", lambda trial: None)
    monkeypatch.setattr(r2_train, "results", lambda *parts, **_: (tmp_path / "r2").joinpath(*parts))

    def refuse(*_):
        raise SystemExit("made by other finders")

    monkeypatch.setattr(r2_train, "make_samples", refuse)
    monkeypatch.setattr(sys, "argv", ["r2_train.py", "--sight", "finders", "--seed", "10", "--trial", "--threads", "4"])
    with pytest.raises(SystemExit, match="other finders"):
        r2_train.main()
    state = TrainingState(tmp_path / "r2" / "main" / rules.run_name("finders", False, 10))
    assert state.read() == "new" and not state.broken()


def test_estimates_are_read_from_their_file(tmp_path, moves_file, estimates, monkeypatch):
    states = finder_states()
    monkeypatch.setattr(r2_data, "finder_states", lambda: states)
    rows = {f"{name}/{entry}": values[entry] for name, values in estimates.items() for entry in values}
    path = tmp_path / "x.npz"
    np.savez_compressed(path, fingerprint=r2_data.fingerprint(states), **rows)
    samples = r2_train.make_samples(moves_file, rules.policy_config("finders", True, 10), path)
    assert samples.left_out == 1 and len(samples.infos) == 12
    np.savez_compressed(path, fingerprint="other", **rows)
    with pytest.raises(SystemExit, match="other finders"):
        r2_data.load_moves(path)


def test_only_finished_trainings_are_evaluated(tmp_path, monkeypatch):
    monkeypatch.setattr(r2_evaluate, "check_repository", lambda trial: None)
    monkeypatch.setattr(r2_evaluate, "results", lambda *parts, **_: (tmp_path / "r2").joinpath(*parts))
    monkeypatch.setattr(sys, "argv", ["r2_evaluate.py", "--name", "x"])
    with pytest.raises(SystemExit, match="not finished"):
        r2_evaluate.main()


def test_the_check_tells_neither_r_nor_who_solved_more(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(r2_check, "check_repository", lambda trial: None)
    monkeypatch.setattr(r2_check, "results", lambda *parts, **_: (tmp_path / "r2").joinpath(*parts))
    monkeypatch.setattr(r2_check, "write_provenance", lambda *_, **__: None)
    monkeypatch.setattr(r2_check, "read_scenes", lambda folder: {"O": {1: True, 2: "no_speeds" in str(folder)}})
    monkeypatch.setattr(r2_check, "read_course", lambda folder: made_up_course(0.7, 0))
    monkeypatch.setattr(sys, "argv", ["r2_check.py"])
    assert r2_check.main() == 0
    shown = json.loads(capfd.readouterr().out)
    stored = json.loads((tmp_path / "r2" / "check" / "verdict" / "verdict.json").read_text())
    assert shown == stored and shown["next"] == "go on"
    values = shown["sights"]["finders"].values()
    assert len(values) == 5 and all(value is True for value in values)


# The rules for reading


def part(mean, half):
    return {"mean": mean, "low": mean - half, "high": mean + half}


@pytest.mark.parametrize(
    ("response", "followed", "expected"),
    [
        (part(-0.20, 0.10), part(-5, 2), analysis.SLOWED),
        (part(-0.15, 0.10), part(-5, 2), analysis.SLOWED),
        (part(-0.15, 0.10), part(-0.1, 0.05), analysis.SLOWED),  # no limit of size in millimetres
        (part(-0.20, 0.10), part(-5, 6), analysis.NOT_IN_MM),
        (part(-0.10, 0.04), part(-3, 2), analysis.RULED_OUT),
        (part(0.00, 0.10), part(0, 2), analysis.RULED_OUT),
        (part(0.20, 0.10), part(5, 2), analysis.RULED_OUT),
        (part(-0.10, 0.07), part(-3, 2), analysis.OPEN_SIZE),
        (part(-0.14, 0.01), part(-3, 2), analysis.OPEN_SIZE),
        (part(-0.10, 0.07), part(-3, 4), analysis.UNDECIDED),
        (part(-0.10, 0.12), part(-3, 2), analysis.UNDECIDED),
        (part(-0.20, 0.25), part(-5, 2), analysis.UNDECIDED),
    ],
)
def test_the_status_of_one_kind_of_sight(response, followed, expected):
    assert analysis.judge_slowing(response, followed, LIMIT) == expected


def test_exactly_one_status_always_applies():
    """The rules of the table in Section 3, written down once more, each on its own."""
    found = set()
    for mean, half, mm, half_mm in product(
        np.linspace(-0.4, 0.3, 57), np.linspace(0.003, 0.4, 30), (-4, -1, 0, 2), (0.5, 3)
    ):
        g, m = part(mean, half), part(mm, half_mm)
        lower, strong = g["high"] < 0, mean <= -LIMIT + 1e-9
        slowed = lower and strong and m["high"] < 0
        ruled_out = g["low"] > -LIMIT
        rules_met = {
            analysis.SLOWED: slowed,
            analysis.NOT_IN_MM: lower and strong and not m["high"] < 0,
            analysis.RULED_OUT: ruled_out,
            analysis.OPEN_SIZE: lower and m["high"] < 0 and not slowed and not ruled_out,
        }
        met = [status for status, yes in rules_met.items() if yes] or [analysis.UNDECIDED]
        assert met == [analysis.judge_slowing(g, m, LIMIT)]
        found |= set(met)
    assert found == set(analysis.STATUSES)


VALID = {sight: {"valid": True, "success_can_be_read": {"O": True, "C": True}} for sight in rules.SIGHTS}


@pytest.mark.parametrize(("exact", "finders"), list(product(analysis.STATUSES, repeat=2)))
def test_h1_needs_both_kinds_of_sight(exact, finders):
    statuses = {"exact": exact, "finders": finders}
    reading, lines = analysis.read_h1(statuses, VALID, {"exact": True, "finders": True})
    if exact == finders == analysis.SLOWED:
        assert reading == "supported"
    elif analysis.RULED_OUT in (exact, finders):
        assert reading == "refuted"
    else:
        assert reading == "undecided"
    named = [line for line in lines if "relevant amount is undecided" in line]
    assert len(named) == [exact, finders].count(analysis.OPEN_SIZE)
    assert all("speeds slow the reaction" in line for line in named)


def test_the_direction_is_named():
    described = analysis.describe_status(analysis.OPEN_SIZE, part(-0.1, 0.07))
    assert "speeds slow the reaction" in described
    assert "smaller slowing is shown" in analysis.describe_status(analysis.RULED_OUT, part(-0.1, 0.04))
    assert "faster" in analysis.describe_status(analysis.RULED_OUT, part(0.1, 0.04))
    assert analysis.describe_status(analysis.RULED_OUT, part(0.0, 0.04)) == analysis.RULED_OUT


def test_a_single_claim_needs_the_wider_intervals():
    statuses = {"exact": analysis.SLOWED, "finders": analysis.UNDECIDED}
    _, strong = analysis.read_h1(statuses, VALID, {"exact": True, "finders": False})
    _, weak = analysis.read_h1(statuses, VALID, {"exact": False, "finders": False})
    assert strong == ["Exact places alone: speeds slow the reaction"] and "only a hint" in weak[0]
    invalid = {**VALID, "finders": {"valid": False}}
    reading, lines = analysis.read_h1({"exact": analysis.SLOWED}, invalid, {"exact": False, "finders": True})
    assert reading == "not tested" and len(lines) == 1 and "only a hint" in lines[0]


@pytest.mark.parametrize(
    ("success", "expected"),
    [
        (part(-10, 9), "drop"), (part(-9.9, 5), "undecided"), (part(-9, 0.5), "relevant drop ruled out"),
        (part(-20, 21), "undecided"), (part(0, 9), "relevant drop ruled out"), (part(12, 5), "rise"),
    ],
)  # fmt: skip
def test_success_drops_only_by_the_rule(success, expected):
    assert analysis.judge_success(success, 10) == expected


def test_harm_is_written_only_for_a_drop():
    success = {(s, r): part(-4, 8) for s, r in product(rules.SIGHTS, "OC")}
    statuses = {"exact": analysis.SLOWED, "finders": analysis.UNDECIDED}
    lines, _ = analysis.read_success(success, VALID, statuses, 10)
    assert not any("harm" in line for line in lines)
    assert "Exact places: speeds slow the reaction to a corrected reading; no drop in success was shown" in lines
    success["exact", "O"] = part(-15, 5)
    lines, _ = analysis.read_success(success, VALID, statuses, 10)
    assert any("harm success, in run O" in line for line in lines) and any("in O alone" in line for line in lines)
    unreadable = {**VALID, "exact": {"valid": True, "success_can_be_read": {"O": False, "C": False}}}
    lines, _ = analysis.read_success(success, unreadable, statuses, 10)
    assert not any("harm" in line or "drop" in line for line in lines if line.startswith("Exact"))
    one = {**VALID, "exact": {"valid": True, "success_can_be_read": {"O": False, "C": True}}}
    lines, _ = analysis.read_success(success, one, statuses, 10)
    assert any(line.endswith("no drop in success was shown in run C") for line in lines)


# The whole analysis on made-up hand paths


def made_up_course(share, seed, possible=0.85, scenes=200, moving=0.8, far=0.2, estimate_error=0.001):
    """Hand paths of a policy that follows a known share of the correction at step 10."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, scenes)
    direction = np.stack([np.cos(angle), np.sin(angle)], -1)
    grows = np.clip((np.arange(15) - 5) / 5, 0, 1)
    course = {"seeds": np.array(rules.unused_seeds(WHOLE["scene_sets"]["main"]))[:scenes]}
    for run, part_of in (("N", 0.0), ("C", share * possible), ("O", possible)):
        hand = np.zeros((scenes, 15, 3))
        hand[..., :2] = -0.04 * part_of * grows[None, :, None] * direction[:, None]
        course |= {
            f"{run}/hand_m": hand,
            f"{run}/direction": direction,
            f"{run}/fastest_rad_s": np.full((scenes, 15), moving),
            f"{run}/distance_m": np.full((scenes, 15), far),
            f"{run}/estimate_error_m": np.full((scenes, 15), estimate_error),
        }
    return course


def made_up_study(shares, solved=None, possible=None, spread=0.02):
    """Numbers and paths of all 28 policies with known R and success, by (sight, use_speeds)."""
    solved, possible = solved or {}, possible or {}
    rng = np.random.default_rng(0)
    policies, courses = {}, {}
    for number, policy in enumerate(rules.main_policies()):
        condition = policy[:2]
        course = made_up_course(shares[condition] + rng.normal(0, spread), number, possible.get(condition, 0.85))
        share = {run: round(200 * s) for run, s in zip("OC", solved.get(condition, (0.6, 0.5)))}
        scenes = {run: {s: i < count for i, s in enumerate(course["seeds"].tolist())} for run, count in share.items()}
        numbers = analysis.measure_policy(course, scenes, WHOLE)
        numbers |= {"validation_loss": 0.05 - 0.01 * policy[1], "training_loss": 0.02}
        numbers |= {f"step_{s}_{n}": 0.5 for s in (0, 7) for n in ("target_error_mm", "swap_followed", "moves")}
        policies[policy], courses[policy] = numbers, course
    return policies, courses


NO_EFFECT = {("exact", False): 0.7, ("exact", True): 0.7, ("finders", False): 0.7, ("finders", True): 0.7}


@pytest.fixture(scope="module")
def whole():
    """Fewer resamples, which only concern the intervals of single policies."""
    settings = rules.settings()
    settings["analysis"]["resamples"] = 50
    return settings


def test_known_effects_get_the_reading_of_the_plan(whole):
    def read(**kinds):
        shares = {**NO_EFFECT, **{(sight, True): share for sight, share in kinds.items()}}
        return analysis.analyse(*made_up_study(shares), whole)

    both = read(exact=0.45, finders=0.5)
    assert both["h1"] == "supported" and set(both["status"].values()) == {analysis.SLOWED}
    assert both["response"]["exact"]["mean"] == pytest.approx(-0.25, abs=0.02)
    assert both["followed_mm"]["exact"]["mean"] == pytest.approx(-0.25 * 34, abs=1)
    assert both["negative_seeds"] == {"exact": 7, "finders": 7} and not both["other_readings"]
    one = read(exact=0.45)
    assert one["h1"] == "refuted" and one["status"]["finders"].startswith(analysis.RULED_OUT)
    assert "Exact places alone: speeds slow the reaction" in one["h1_lines"]
    assert read()["h1"] == "refuted"


def test_an_effect_of_the_divisor_alone_is_no_slowing(whole):
    shares = {**NO_EFFECT, ("finders", True): 0.7 * 0.65 / 0.9, ("exact", True): 0.45}
    possible = {("finders", False): 0.65, ("finders", True): 0.9}
    result = analysis.analyse(*made_up_study(shares, possible=possible, spread=0.01), whole)
    assert result["response"]["finders"]["mean"] < -0.15 and result["status"]["finders"] == analysis.NOT_IN_MM
    assert result["h1"] == "undecided"
    assert any("common divisor" in line for line in result["other_readings"])


def test_intervals_have_six_degrees_of_freedom(whole):
    result = analysis.analyse(*made_up_study(NO_EFFECT), whole)
    seeds = result["response"]["exact"]["seeds"]
    half = 2.4469 * np.std(seeds, ddof=1) / np.sqrt(7)
    assert len(seeds) == 7 and result["response"]["exact"]["high"] == pytest.approx(np.mean(seeds) + half, abs=1e-5)
    assert result["success_points"]["exact, run O"] == interval([0.0] * 7, 0.9875)


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"solved": {("finders", False): (0.39, 0.3), ("finders", True): (0.39, 0.3)}}, "one group can do the task"),
        ({"possible": {("finders", True): 0.59}}, "the correction can be followed"),
    ],
)
def test_an_invalid_kind_of_sight_gets_no_status(whole, changes, failed):
    shares = {**NO_EFFECT, ("exact", True): 0.4, ("finders", True): 0.4}
    result = analysis.analyse(*made_up_study(shares, **changes), whole)
    conditions = result["validity"]["finders"]["conditions"]
    assert [name for name, met in conditions.items() if not met] == [failed]
    assert result["h1"] == "not tested" and set(result["status"]) == {"exact"}
    assert not any("Finders" in line for line in [*result["h1_lines"], *result["h2"], *result["other_readings"]])
    assert np.isfinite(result["response"]["finders"]["mean"])  # the numbers stay


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({"moving": 0.3}, "the arm is in motion at the correction"),
        ({"far": 0.1}, "the hand is far until the measured step"),
    ],
)
def test_motion_and_distance_belong_to_validity(whole, change, failed):
    points = [[r2_check.check_instrument(made_up_course(0.7, s, **change), whole) for s in range(7)]] * 2
    solved = {run: np.full((2, 7), 0.5) for run in "OC"}
    found = analysis.judge_validity(solved, points, whole)["conditions"]
    assert [name for name, met in found.items() if not met] == [failed]


def test_one_policy_that_differs_before_the_correction_makes_it_invalid(whole):
    courses = [[made_up_course(0.7, s) for s in range(7)] for _ in range(2)]
    courses[1][3]["C/hand_m"][0, 2, 0] += 0.001
    points = [[r2_check.check_instrument(c, whole) for c in group] for group in courses]
    found = analysis.judge_validity({run: np.full((2, 7), 0.5) for run in "OC"}, points, whole)
    assert not found["valid"] and not found["conditions"]["C and N are equal before the correction"]


def test_success_outside_the_readable_range_is_not_read(whole):
    solved = {("exact", False): (0.99, 0.5), ("exact", True): (0.99, 0.5)}
    result = analysis.analyse(*made_up_study(NO_EFFECT, solved), whole)
    assert "Exact places, run O: success cannot be read" in result["h2"] and "exact_C" in result["h2_status"]


def test_pairs_leave_out_the_same_scenes(whole):
    first, second = made_up_course(0.7, 0), made_up_course(0.5, 1)
    first["N/distance_m"][:30, 9] = 0.1
    second["O/estimate_error_m"][20:60, 5] = 0.03
    second["O/estimate_error_m"][100:, 9] = 0.03  # at another step: no reason to leave it out
    numbers = analysis.pair_numbers(first, second, whole)
    assert (numbers["scenes_far"], numbers["scenes_with_good_estimates"]) == (170, 160)
    assert numbers["far_only"] == pytest.approx(-0.2) and numbers["common_divisor"] == pytest.approx(-0.2)


def test_cheaper_signs_are_counted_with_their_direction():
    policies, _ = made_up_study({**NO_EFFECT, ("exact", True): 0.4})
    rows = {(r["sight"], r["sign"]): r for r in analysis.count_hidden(policies, WHOLE["seeds"])}
    row = rows["exact", "validation_loss"]
    assert (row["lower_R"], row["looks_better_with_speeds"], row["both"]) == (7, 7, 7)
    assert rows["exact", "step_7_swap_followed"]["looks_better_with_speeds"] == 0


@pytest.fixture
def study_folder(tmp_path, monkeypatch, whole):
    """A complete study on disk, with a slowing for both kinds of sight."""
    root = tmp_path / "r2"
    for module in (analysis, rules):
        monkeypatch.setattr(module, "results", lambda *parts, **_: root.joinpath(*parts))
    monkeypatch.setattr(analysis, "settings", lambda: whole)
    monkeypatch.setattr(analysis, "check_repository", lambda trial: None)
    monkeypatch.setattr(analysis, "write_provenance", lambda *_, **__: None)
    monkeypatch.setattr(sys, "argv", ["r2_analyse.py"])
    made = {"git_commit": "abc", "uncommitted_changes": False, "study": whole}
    for policy in rules.main_policies():
        folder = root / "main" / rules.run_name(*policy)
        with TrainingState(folder).running():
            folder.mkdir(parents=True)
        course = made_up_course(0.45 if policy[1] else 0.7, hash(policy) % 1000)
        for part_name in ("", "scenes", "offline"):
            (folder / part_name).mkdir(exist_ok=True)
            (folder / part_name / "provenance.json").write_text(json.dumps(made))
        np.savez(folder / "scenes" / "course.npz", **course)
        rows = [f"{run},{seed},{run != 'N'},{seed % 2 == 0}" for run in "OCN" for seed in course["seeds"]]
        (folder / "scenes" / "scenes.csv").write_text("run,seed,full,success\n" + "\n".join(rows))
        (folder / "validation.csv").write_text("step,loss,training_loss\n1,0.05,0.02\n")
        numbers = {"moves": 100, "target_error_mm": 5.0, "swap_followed": 0.9}
        (folder / "offline" / "offline.json").write_text(json.dumps({"step_0": numbers, "step_7": numbers}))
    (root / "check" / "verdict").mkdir(parents=True)
    (root / "check" / "verdict" / "verdict.json").write_text(json.dumps({"next": "go on"}))
    (root / "estimates").mkdir()
    (root / "estimates" / "errors.json").write_text(json.dumps({"train": {"moves": 299, "median_mm": 1.0}}))
    return root


def test_the_report_holds_every_policy_and_every_broken_training(study_folder, capsys):
    state = TrainingState(study_folder / "main" / "exact_speeds_seed_10_extra")
    with pytest.raises(KeyboardInterrupt), state.running():
        raise KeyboardInterrupt
    state.settle()
    assert analysis.main() == 0
    report = (study_folder / "analysis" / "report.md").read_text(encoding="utf-8")
    assert report in capsys.readouterr().out.replace("\r", "")
    assert "both kinds of good sight): supported** (trained without joint error)." in report
    assert "with finders against exact places" in report
    assert "trained without joint error" in report and "came from numbers of R1" in report
    every = report.split("## Every policy")[1].split("##")[0]
    assert every.count("speeds |") == 28
    assert "interrupted | no process held it any more" in report
    assert "All 28 runs were trained, evaluated and measured offline at commit `abc`" in report
    with pytest.raises(SystemExit, match="never overwritten"):
        analysis.main()


def test_the_analysis_refuses_an_incomplete_study(study_folder):
    folder = study_folder / "main" / rules.run_name("finders", True, 16)
    made = json.loads((folder / "provenance.json").read_text())
    (folder / "provenance.json").write_text(json.dumps({**made, "uncommitted_changes": True}))
    with pytest.raises(SystemExit, match="not committed"):
        analysis.main()
    (folder / "offline").rename(folder / "offline_unfinished")
    with pytest.raises(SystemExit, match="finders_speeds_seed_16"):
        analysis.main()
    assert not (study_folder / "analysis").exists()


def test_the_report_of_an_invalid_kind_of_sight_says_so(whole):
    shares = {**NO_EFFECT, ("exact", True): 0.4}
    policies, courses = made_up_study(shares, possible={("finders", True): 0.5})
    result = analysis.analyse(policies, courses, whole)
    result |= {"joint_noise_rad": 0.02, "scene_by_scene": {}, "broken_trainings": [], "commits": {"x": {"training": "abc"}}}
    result["estimate_errors"] = {"train": {"moves": 299}}
    report = analysis.write_report(result, policies, whole)
    assert "Finders: **invalid**, no status. Not met: the correction can be followed" in report
    assert "good sight): not tested** (trained with a joint error of 0.02 rad)." in report
    assert "with a joint error of 0.02 rad" in report and "may have caused or weakened" in report


def test_an_unfinished_folder_never_counts(tmp_path):
    with pytest.raises(KeyboardInterrupt), rules.whole_folder(tmp_path / "scenes"):
        raise KeyboardInterrupt
    assert not (tmp_path / "scenes").exists()
    started = time.monotonic()
    with rules.whole_folder(tmp_path / "scenes") as part_folder:
        (part_folder / "x").touch()
    assert (tmp_path / "scenes" / "x").exists() and time.monotonic() - started < 5
