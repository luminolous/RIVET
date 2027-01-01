"""Stage B of the pilot study R1: the three image policies, their training and their evaluation."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "research"))

import evaluate_stage_b as evaluation
import image_policy
import study as rules
import train_stage_b as train
from image_policy import ImageSamples, ImageTransformer, PlaceHead, vary_images

from rivet.control import HandKinematics
from rivet.data import Episode, EpisodeWriter
from rivet.data.episodes import decode_image, encode_image
from rivet.envs import STATE_SIZES, encode_action
from rivet.policy.images import CELL, Cameras, ObjectFinder
from rivet.policy.samples import CommandEncoder
from rivet.tasks import load_layout

SETTINGS = image_policy.stage_b()
ENCODER = CommandEncoder(load_layout(rules.load_config("tasks")))
KINEMATICS = HandKinematics()
READY = np.array([0.0, 0.6, 0.0, 1.5, 0.0, 1.04, 0.0])
CAMERAS = {"wrist_cam": (128, 128), "overhead_cam": (192, 128)}
KINDS = list(rules.load_config("finder")["symmetry"])
SPEEDS = [*range(7, 14), *range(20, 26)]  # arm and hand speeds in the joined state


def small_config(version, steps=2):
    config = image_policy.version_config(version)
    config["model"].update(width=32, heads=2, encoder_layers=1, decoder_layers=1)
    config["training"].update(
        steps=steps, batch_size=8, warmup_steps=1, log_every=1, validate_every=steps, save_every=steps
    )
    return config


def made_up_move(seed, task="fetch", length=14):
    rng = np.random.default_rng(seed)
    arms = READY + np.linspace(0, 1, length)[:, None] * rng.uniform(-0.3, 0.3, 7)
    state = {name: rng.normal(size=(length, size)).astype(np.float32) for name, size in STATE_SIZES.items()}
    state["arm_positions_rad"] = arms.astype(np.float32)
    poses = np.zeros((length, 2, 7), np.float32)
    poses[:, :, 3] = 1
    poses[:, 0, :3] = rng.uniform([-0.2, 0.2, 0.01], [0.2, 0.6, 0.01])
    poses[:, 1, :3] = rng.uniform([-0.2, 0.2, 0.01], [0.2, 0.6, 0.01])
    named = task != "tidy"
    return Episode(
        info={"seed": seed, "move": 0, "task": task, "command_kind": "nut" if named else "",
              "command_place": "hand_over_zone" if named else "", "object": "nut_1", "kind": "nut",
              "place": "hand_over_zone", "objects": ["nut_1", "pcb"]},
        actions=np.stack([encode_action(*KINEMATICS.pose(arm), np.zeros(6)) for arm in [*arms[1:], arms[-1]]]),
        state=state,
        images={
            name: [encode_image(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), 90) for _ in range(length)]
            for name, (w, h) in CAMERAS.items()
        },
        object_poses=poses,
    )  # fmt: skip


@pytest.fixture(scope="module")
def moves_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("moves") / "moves.h5"
    with EpisodeWriter(path, {}) as writer:
        for seed in range(6):
            writer.add(seed, {"problem": ""}, [made_up_move(seed, "tidy" if seed == 5 else "fetch")])
    return path


REAL_NETWORK = image_policy._frozen_network


@pytest.fixture(autouse=True)
def frozen(monkeypatch):
    """A small network in place of DINOv2, so that the tests need no download."""
    monkeypatch.setattr(image_policy, "_frozen_network", lambda *_: FakeDino())


class FakeDino:
    """Answers as `Dinov2Model`: one token for the image, then one per square of 14 pixels."""

    def __call__(self, images):
        squares = torch.nn.functional.avg_pool2d(images, 14).flatten(2).transpose(1, 2).repeat(1, 1, 128)
        self.last_hidden_state = torch.cat([torch.full_like(squares[:, :1], 1e6), squares], 1)
        return self


def batch_of(path, version="b", count=8):
    samples = ImageSamples(path, small_config(version), ENCODER)
    return torch.utils.data.default_collate([samples[5 * i] for i in range(count)])


def make_model(version, seed=0):
    torch.manual_seed(seed)
    return ImageTransformer(small_config(version), ENCODER.size)


# The plan and its config


def test_the_config_says_what_the_plan_says():
    policy, training = SETTINGS["policy"], SETTINGS["policy"]["training"]
    assert (policy["tasks"], policy["use_speeds"], policy["exact_poses"]) == (["fetch", "sort", "tidy"], False, False)
    assert (training["seed"], training["steps"], training["batch_size"]) == (0, 40000, 64)
    assert (training["learning_rate"], training["joint_noise_rad"]) == (2e-4, 0.0)
    assert training["first_steps"] == {"count": 10, "weight": 3.0}
    assert policy["model"] == {"width": 256, "heads": 4, "encoder_layers": 3, "decoder_layers": 3, "dropout": 0.0}
    assert SETTINGS["versions"]["b"]["places"] == {"loss_weight": 1.0, "offset_weight": 0.5}
    assert SETTINGS["versions"]["c"]["pretrained"]["revision"].startswith("ed25f3a")
    assert set(SETTINGS["versions"]) == {"a", "b", "c"} and not SETTINGS["versions"]["a"]
    assert rules.unused_seeds(SETTINGS["scenes"]) == range(2070300, 2070400)
    assert SETTINGS["enough_solved"] == 0.2


def test_the_scenes_belong_to_stage_b_alone():
    mine = set(rules.unused_seeds(SETTINGS["scenes"]))
    study = rules.study()
    for entry in [*study["scene_sets"].values(), study["recordings"]]:
        assert mine.isdisjoint(rules.unused_seeds(entry))


def test_image_sizes_match_the_cameras():
    for name, entry in rules.load_config("observation")["cameras"].items():
        assert SETTINGS["policy"]["cameras"][name] == entry["image_size"]


def test_the_analysis_of_stage_a_does_not_know_stage_b():
    folder = Path(image_policy.__file__).parent
    for name in ("analyse_stage_a", "train_study", "run_checks", "study", "response", "sight"):
        text = (folder / f"{name}.py").read_text(encoding="utf-8")
        assert not any(word in text for word in ("r1_b", "image_policy", "evaluate_stage_b", "train_stage_b"))


def old_file(path):
    """A file as it was when `policy_fetch` was trained."""
    command = ["git", "show", f"d51faed:{path}"]
    done = subprocess.run(command, cwd=rules.REPOSITORY, capture_output=True, text=True, check=False)
    if done.returncode:
        pytest.skip("the history of the repository is not here")
    return done.stdout


def test_all_settings_but_the_named_ones_are_those_of_policy_fetch():
    old, new = yaml.safe_load(old_file("configs/policy_fetch.yaml")), image_policy.version_config("a")
    del old["evaluation"]
    assert new.pop("version") == "a" and new.pop("use_speeds") is False
    assert new["training"].pop("first_steps") == {"count": 10, "weight": 3.0}
    assert new == old


def test_network_and_image_changes_are_those_of_policy_fetch(moves_file):
    old = {"__name__": "old_images"}
    exec(compile(old_file("src/rivet/policy/images.py"), "old_images", "exec"), old)  # noqa: S102
    encoder = old["ImageEncoder"](CAMERAS, 32)
    mine = make_model("a").images
    encoder.load_state_dict(mine.state_dict())
    batch, changes = batch_of(moves_file), SETTINGS["policy"]["training"]["image_changes"]
    assert torch.equal(torch.cat([*mine(batch).values()], 1), encoder(batch))
    results = []
    for vary in (vary_images, old["vary_images"]):
        torch.manual_seed(3)
        results.append(vary(batch, changes))
    assert all(torch.equal(results[0][camera], results[1][camera]) for camera in CAMERAS)


# What a policy reads


@pytest.mark.parametrize("version", ["a", "b", "c"])
def test_samples_never_hold_poses(moves_file, version):
    batch = batch_of(moves_file, version)
    extra = {f"{c}/{key}" for c in CAMERAS for key in ("kind", "pixel")} if version == "b" else set()
    known = {"state", "hand_position", "hand_rotation", "command", "actions", "is_real", "weight"}
    assert set(batch) == known | set(CAMERAS) | extra


def test_labels_are_no_input(moves_file):
    model, batch = make_model("b").eval(), batch_of(moves_file)
    before = model.predict(batch)
    changed = {**batch, "object_pose": torch.randn(8, 7), "estimate": torch.randn(8, 8)}
    for camera in CAMERAS:
        changed[f"{camera}/pixel"] = torch.randn_like(batch[f"{camera}/pixel"]) * 50
        changed[f"{camera}/kind"] = torch.full_like(batch[f"{camera}/kind"], 3)
    assert torch.equal(model.predict(changed), before)
    without = {key: values for key, values in batch.items() if "/" not in key}
    assert torch.equal(model.predict(without), before)


@pytest.mark.parametrize("version", ["a", "b", "c"])
def test_images_matter_and_speeds_do_not(moves_file, version):
    model, batch = make_model(version).eval(), batch_of(moves_file, version)
    before, state = model.predict(batch), batch["state"].clone()
    state[:, SPEEDS] += 1
    assert torch.equal(model.predict({**batch, "state": state}), before)
    for camera in CAMERAS:
        assert not torch.allclose(model.predict({**batch, camera: 255 - batch[camera]}), before)


def test_the_command_is_that_of_policy_fetch(moves_file):
    samples = ImageSamples(moves_file, small_config("a"), ENCODER)
    assert np.array_equal(samples[0]["command"], ENCODER.encode("fetch", "nut", "hand_over_zone"))
    assert np.array_equal(samples[len(samples) - 1]["command"], ENCODER.encode("tidy", None, None))
    assert [samples[i]["weight"] for i in (0, 9, 10)] == [3, 3, 1]


def test_exact_poses_are_refused():
    with pytest.raises(ValueError, match="must not get exact"):
        ImageTransformer({**small_config("a"), "exact_poses": True}, ENCODER.size)


# The encoders


def test_all_versions_have_the_same_tokens(moves_file):
    for version in "abc":
        tokens = make_model(version).images(batch_of(moves_file, version))
        assert {name: tuple(t.shape) for name, t in tokens.items()} == {
            "wrist_cam": (8, 64, 32),
            "overhead_cam": (8, 96, 32),
        }


def test_the_pretrained_network_is_frozen_and_not_saved(moves_file):
    model = make_model("c")
    model.train()
    model.loss(batch_of(moves_file, "c")).backward()
    names = {name for name, _ in model.images.named_parameters()}
    assert names == {"network.weight", "network.bias", "squares.wrist_cam", "squares.overhead_cam"}
    assert all(p.grad is not None for p in model.parameters())
    assert {name.removeprefix("images.") for name in model.state_dict() if name.startswith("images.")} == names


def test_the_real_pretrained_network_fits(monkeypatch, moves_file):
    settings = SETTINGS["versions"]["c"]["pretrained"]
    if not (rules.REPOSITORY / settings["folder"]).exists():
        pytest.skip("DINOv2 is not downloaded")
    monkeypatch.setattr(image_policy, "_frozen_network", REAL_NETWORK)
    network = REAL_NETWORK(settings["folder"], settings["sha256"], "cpu")
    assert not network.training and not any(p.requires_grad for p in network.parameters())
    model = make_model("c")
    model.train()
    model.loss(batch_of(moves_file, "c")).backward()
    assert not network.training and all(p.grad is None for p in network.parameters())
    tokens = model.images(batch_of(moves_file, "c"))
    assert [t.shape[1] for t in tokens.values()] == [64, 96]
    with pytest.raises(ValueError, match="does not hold the encoder"):
        REAL_NETWORK(settings["folder"], "0" * 64, "cpu")


def test_the_image_is_scaled_to_the_squares_of_the_pretrained_network(monkeypatch):
    seen = []
    network = FakeDino()

    def note(images):
        seen.append(images)
        return network(images)

    monkeypatch.setattr(image_policy, "_frozen_network", lambda *_: note)
    white = {name: torch.full((1, h, w, 3), 255, dtype=torch.uint8) for name, (w, h) in CAMERAS.items()}
    make_model("c").images(white)
    assert [tuple(images.shape) for images in seen] == [(1, 3, 112, 112), (1, 3, 112, 168)]
    assert torch.allclose(seen[0][0, :, 5, 5], torch.tensor([2.2489, 2.4286, 2.6400]), atol=1e-3)


def test_tokens_keep_the_order_of_the_squares(moves_file):
    # A bright square must change the token at its place most, in both kinds of encoder.
    for version in "ac":
        encoder = make_model(version).images
        dark = {name: torch.zeros(1, h, w, 3) for name, (w, h) in CAMERAS.items()}
        bright = {name: image.clone() for name, image in dark.items()}
        bright["overhead_cam"][0, 32:48, 80:96] = 255  # row 2, column 5
        change = (encoder(bright)["overhead_cam"] - encoder(dark)["overhead_cam"])[0].norm(dim=-1)
        assert int(change.argmax()) == 2 * 12 + 5


# The labels of version b


def test_labels_are_where_the_cameras_see_the_objects(moves_file):
    samples = ImageSamples(moves_file, small_config("b"), ENCODER)
    views = Cameras(rules.load_config("observation"))
    move, sample = made_up_move(1), samples[14 + 3]
    for camera in CAMERAS:
        points = move.object_poses[3, :, :3].astype(float)
        if camera == "overhead_cam":
            points[:, 2] = 0
        pixels, inside = views.view(camera, move.state["arm_positions_rad"][3]).project(points)
        expected = [KINDS.index(kind) if seen else -1 for kind, seen in zip(("nut", "pcb"), inside)]
        assert sample[f"{camera}/kind"].tolist() == expected
        assert np.allclose(sample[f"{camera}/pixel"][inside], pixels[inside], atol=1e-3)
    assert (sample["overhead_cam/kind"] >= 0).all()


def perfect_answers(head, kind, pixel):
    """What a head would have to say to be right about one object."""
    rows, columns = head._shape
    scores = torch.full((1, len(KINDS), rows * columns + 1), -50.0)
    scores[:, :, -1] = 50
    row, column = int(pixel[1] // 16), int(pixel[0] // 16)
    scores[0, kind, row * columns + column], scores[0, kind, -1] = 50, -50
    offset = torch.zeros(1, len(KINDS), 2, rows, columns)
    across, down = torch.arange(columns) + 0.5, torch.arange(rows) + 0.5
    offset[0, kind, 0] = pixel[0] / 16 - across
    offset[0, kind, 1] = (pixel[1] / 16 - down)[:, None]
    return scores.log_softmax(-1), offset, torch.zeros_like(offset)


def test_the_place_loss_is_that_of_the_finder_in_larger_squares(monkeypatch):
    head = PlaceHead(KINDS, 32, CAMERAS["overhead_cam"])
    answers = {"kind": torch.tensor([[2, -1]]), "pixel": torch.tensor([[[88.0, 40.0], [0.0, 0.0]]])}
    outputs = perfect_answers(head, 2, torch.tensor([88.0, 40.0]))
    monkeypatch.setattr(PlaceHead, "forward", lambda self, tokens: outputs)
    tokens = torch.zeros(1, 96, 32)
    right = head.loss(tokens, answers)
    assert right["offset"] < 1e-5
    wrong = head.loss(tokens, {**answers, "pixel": answers["pixel"] + 48})
    assert wrong["place"] > right["place"] + 1 and wrong["offset"] > 1

    # The released loss gives the same for the same answers in its own cells.
    finder = ObjectFinder(KINDS, [8, 8, 8, 8])
    monkeypatch.setattr(ObjectFinder, "forward", lambda self, images: outputs)
    scaled = {"kind": answers["kind"], "pixel": answers["pixel"] * CELL / 16, "direction": torch.zeros(1, 2, 2)}
    released = finder.loss(tokens, scaled)
    assert (released["place"], released["offset"]) == (right["place"], right["offset"])


def test_the_head_answers_in_the_order_of_the_tokens():
    head = PlaceHead(KINDS, 32, CAMERAS["overhead_cam"])
    tokens = torch.zeros(1, 96, 32)
    tokens[0, 2 * 12 + 5] = 1
    empty = [part[0] for part in head(torch.zeros(1, 96, 32))]
    belief, offset = (after[0] - before for after, before in zip(head(tokens)[:2], empty))
    assert (offset.abs().sum((0, 1)) > 0).nonzero().tolist() == [[2, 5]]
    belief = belief[:, :-1] - belief[:, :1]  # without the sum that all entries share
    assert belief.abs().sum(0).nonzero().tolist() == [[29]]


def test_version_b_adds_the_place_loss_in_training_only(moves_file):
    model, batch = make_model("b"), batch_of(moves_file)
    alone = make_model("a")
    alone.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("places.")})
    parts = model.place_errors(batch)
    model.train()
    expected = alone.loss(batch) + 1.0 * (parts["place"] + 0.5 * parts["offset"])
    assert torch.allclose(model.loss(batch), expected)
    assert torch.allclose(model.eval().loss(batch), alone.loss(batch))


def test_versions_a_and_b_start_from_the_same_weights():
    first, second = make_model("a").state_dict(), make_model("b").state_dict()
    assert all(torch.equal(values, second[name]) for name, values in first.items())


def test_places_shift_with_the_image():
    torch.manual_seed(0)
    image = torch.zeros(20, 128, 128, 3, dtype=torch.uint8)
    image[:, 60, 70] = 255
    pixel = torch.tensor([[[70.5, 60.5], [0.5, 0.5]]]).repeat(20, 1, 1)
    batch = {"wrist_cam": image, "wrist_cam/pixel": pixel, "wrist_cam/kind": torch.zeros(20, 2, dtype=torch.long)}
    result = vary_images(batch, {"shift_pixels": {"wrist_cam": 3}, "brightness": 0.0, "contrast": 0.0})
    moved = 0
    for i in range(20):
        row, column = divmod(int(result["wrist_cam"][i, :, :, 0].argmax()), 128)
        assert result["wrist_cam/pixel"][i, 0].tolist() == [column + 0.5, row + 0.5]
        moved += (row, column) != (60, 70)
        outside = bool((result["wrist_cam/pixel"][i, 1] < 0).any())
        assert result["wrist_cam/kind"][i].tolist() == [0, -1 if outside else 0]
    assert moved > 10


# Training


@pytest.mark.parametrize("version", ["a", "b", "c"])
def test_a_training_runs_and_its_policy_acts(moves_file, tmp_path, version):
    config = small_config(version)
    samples = ImageSamples(moves_file, config, ENCODER)
    trainer = train.ImageTrainer(tmp_path / version, config, samples, samples, ENCODER.size, "cpu")
    assert isinstance(trainer.model, ImageTransformer)
    trainer.run()
    assert (tmp_path / version / "places.csv").exists() == (version == "b")
    model, config, step = image_policy.load_image_model(tmp_path / version / "checkpoints" / "step_000002.pt")
    assert step == 2 and not any("places" in name for name in model.state_dict())
    policy = image_policy.make_image_policy(model, config, ENCODER)
    assert not policy.uses_exact_poses
    policy.start("fetch", "nut", "hand_over_zone")
    move = made_up_move(0)
    observation = {name: values[0] for name, values in move.state.items()}
    observation |= {name: decode_image(images[0]) for name, images in move.images.items()}
    action = policy.act(observation)
    assert action.shape == (15,) and np.isfinite(action).all()
    with pytest.raises(ValueError, match="must not get"):
        policy.act(observation, np.zeros(7))
    batch = torch.utils.data.default_collate([samples[0]])
    assert np.allclose(policy._chunks[0][1], model.predict(batch)[0], atol=1e-4)


def test_all_versions_get_the_same_batches(moves_file, tmp_path, monkeypatch):
    seen = {}
    for version in "abc":
        config = small_config(version, steps=3)
        samples = ImageSamples(moves_file, config, ENCODER)
        trainer = train.ImageTrainer(tmp_path / version, config, samples, samples, ENCODER.size, "cpu")
        batches = seen[version] = []
        loss = trainer.model.loss
        monkeypatch.setattr(trainer.model, "loss", lambda b, loss=loss, batches=batches: batches.append(b) or loss(b))
        trainer.run()
    for version in "bc":
        for mine, first in zip(seen[version], seen["a"], strict=True):
            assert all(torch.equal(mine[key], first[key]) for key in ("state", *CAMERAS))


def test_a_stopped_training_goes_on(moves_file, tmp_path):
    config = small_config("b", steps=4)
    config["training"]["save_every"] = 2
    samples = ImageSamples(moves_file, config, ENCODER)

    def trainer():
        return train.ImageTrainer(tmp_path / "b", config, samples, samples, ENCODER.size, "cpu")

    first = trainer()
    save = first._save
    first._save = lambda: (save(), (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        first.run()
    assert train.last_step_done(tmp_path / "b", 4) == (False, True)
    second = trainer()
    assert second.step == 2
    second.run()
    assert train.last_step_done(tmp_path / "b", 4) == (True, True)
    with (tmp_path / "b" / "training.csv").open(newline="") as file:
        assert [int(row["step"]) for row in csv.DictReader(file)] == [1, 2, 3, 4]


@pytest.mark.parametrize("damage", ["missing", "cut off"])
def test_a_cut_while_saving_the_last_step_is_repaired(moves_file, tmp_path, damage):
    config = small_config("a")
    samples = ImageSamples(moves_file, config, ENCODER)
    for attempt in range(2):
        trainer = train.ImageTrainer(tmp_path / "a", config, samples, samples, ENCODER.size, "cpu")
        assert trainer.step == 2 * attempt
        trainer.run()
        assert train.last_step_done(tmp_path / "a", 2) == (True, True)
        last = tmp_path / "a" / "checkpoints" / "step_000002.pt"
        if damage == "missing":
            last.unlink()
        else:
            last.write_bytes(last.read_bytes()[:5000])
        assert train.last_step_done(tmp_path / "a", 2) == (False, True)


@pytest.mark.parametrize("version", ["a", "b", "c"])
def test_16_bit_arithmetic_works(moves_file, version):
    model, batch = make_model(version).train(), batch_of(moves_file, version)
    exact = model.loss(batch)
    with torch.autocast("cpu", torch.bfloat16):
        loss = model.loss(batch)
    loss.backward()
    assert loss.item() == pytest.approx(exact.item(), rel=0.05)


def test_time_per_step_leaves_out_the_first_steps():
    rows = [{"step": "50", "seconds": "60"}, {"step": "100", "seconds": "5"}, {"step": "200", "seconds": "25"}]
    assert train.seconds_per_step(rows, 50) == pytest.approx(0.2)
    settings = {"steps": 36000, "validate_every": 1000}
    assert train.expected_hours(0.2, 10, settings) == pytest.approx(2.1)


@pytest.mark.parametrize(("answer", "trained"), [("", []), ("no", []), ("yes", ["a", "b", "c"])])
def test_nothing_is_trained_without_a_yes(monkeypatch, tmp_path, answer, trained):
    done = []
    monkeypatch.setattr(sys, "argv", ["train_stage_b.py"])
    monkeypatch.setattr(train, "check_repository", lambda trial: None)
    monkeypatch.setattr(train, "results_folder", lambda *parts, **_: tmp_path.joinpath(*parts))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(train, "time_versions", lambda folder, versions, workers: done.append("timing") or {})
    monkeypatch.setattr(train, "free_memory", lambda: None)
    monkeypatch.setattr(train, "make_trainer", lambda *_: None)
    monkeypatch.setattr(train, "train", lambda version, *_, **__: done.append(version))
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert train.main() == 0
    assert done == ["timing", *trained]


# Evaluation


def test_the_other_scene_shows_the_same_kind_elsewhere():
    places = np.array([[0.3, 0.0], [0.5, 0.0], [0.35, 0.0], [0.5, 0.1]])
    assert evaluation.other_scenes(["nut", "pcb", "nut", "nut"], places, 0.15).tolist() == [3, -1, 3, 0]


class SeeingModel:
    """Goes a share of the way to the place that is written into its image."""

    def __init__(self, share):
        self._share = share

    def predict(self, batch):
        actions = torch.zeros(len(batch["wrist_cam"]), 16, 15)
        actions[:, :, :2] = self._share * batch["wrist_cam"][:, None]
        return actions


@pytest.mark.parametrize("share", [0.0, 0.4, 1.0])
def test_the_swap_finds_how_far_a_policy_follows_the_images(share):
    places = np.random.default_rng(0).uniform([0.3, -0.25], [0.5, 0.25], (30, 2))
    batch = {"wrist_cam": torch.tensor(places, dtype=torch.float32), "actions": torch.zeros(30, 16, 15)}
    offline = rules.study()["offline"]
    result = evaluation.measure(SeeingModel(share), batch, ["nut"] * 30, places, ["wrist_cam"], offline)
    assert result["swap_followed"] == pytest.approx(share, abs=1e-4)
    assert result["swapped_moves"] == 30
    expected = 1000 * np.sort(np.linalg.norm(share * places, axis=1))[14]  # the lower middle value, as in stage A
    assert result["target_error_mm"] == pytest.approx(expected, abs=0.1)


def test_the_named_object_is_found_at_the_right_step(tmp_path):
    path, moves = tmp_path / "moves.h5", [made_up_move(seed) for seed in range(3)]
    for move in moves:
        move.object_poses[7:, 0, 0] += 0.05
    with EpisodeWriter(path, {}) as writer:
        for seed, move in enumerate(moves):
            writer.add(seed, {"problem": ""}, [move])
    samples = ImageSamples(path, small_config("a"), ENCODER)
    for step in (0, 7):
        kinds, places = evaluation.named_places(path, samples, step)
        assert kinds == ["nut"] * 3
        assert np.allclose(places, [move.object_poses[step, 0, :2] for move in moves])


def evaluated(monkeypatch, tmp_path, steps=40000):
    """Run the evaluation of version a with everything slow replaced. Returns the seeds it used."""
    used = []
    (tmp_path / "b" / "a" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (tmp_path / "b" / "a" / "checkpoints" / f"step_{steps:06d}.pt").touch()
    monkeypatch.setattr(sys, "argv", ["evaluate_stage_b.py", "--version", "a"])
    monkeypatch.setattr(evaluation, "check_repository", lambda trial: None)
    monkeypatch.setattr(evaluation, "write_provenance", lambda *_, **__: None)
    monkeypatch.setattr(evaluation, "results_folder", lambda *parts, **_: tmp_path.joinpath(*parts))
    monkeypatch.setattr(evaluation, "measure_offline", lambda *_: {})
    monkeypatch.setattr(evaluation, "evaluate", lambda path, folder, seeds, jobs: used.extend(seeds) or [{"success": 1}])
    evaluation.main()
    return used


def test_only_finished_trainings_are_evaluated_once_and_on_the_planned_scenes(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="not finished"):
        evaluated(monkeypatch, tmp_path, steps=35000)
    assert evaluated(monkeypatch, tmp_path) == list(range(2070300, 2070400))
    with pytest.raises(SystemExit, match="evaluated already"):
        evaluated(monkeypatch, tmp_path)


def test_an_interrupted_evaluation_can_be_repeated(monkeypatch, tmp_path):
    target = tmp_path / "scenes"
    with pytest.raises(KeyboardInterrupt), evaluation.whole_folder(target) as folder:
        (folder / "scenes.csv").write_text("half")
        raise KeyboardInterrupt
    assert not target.exists()
    with evaluation.whole_folder(target) as folder:
        (folder / "scenes.csv").write_text(json.dumps("whole"))
    assert [path.name for path in tmp_path.iterdir()] == ["scenes"]


def test_the_rule_asks_for_20_of_100_in_one_version():
    assert evaluation.judge({"a": 0, "b": 19, "c": 20}, 100, 0.2)["main_study_possible"]
    result = evaluation.judge({"a": 19, "b": 19, "c": 19}, 100, 0.2)
    assert not result["main_study_possible"] and not any(result["passed"].values())


def test_the_summary_refuses_other_scenes(tmp_path):
    for version in "abc":
        folder = tmp_path / version / "scenes"
        folder.mkdir(parents=True)
        rows = "\n".join(f"{seed},{seed < 2070325}" for seed in range(2070300, 2070400))
        (folder / "scenes.csv").write_text(f"seed,success\n{rows}\n", encoding="utf-8")
    assert evaluation.summarise(tmp_path)["solved"] == {"a": 25, "b": 25, "c": 25}
    (tmp_path / "c" / "scenes" / "scenes.csv").write_text("seed,success\n2070300,True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="version c"):
        evaluation.summarise(tmp_path)
