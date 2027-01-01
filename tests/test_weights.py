import hashlib
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_weights  # noqa: E402

NAME = "run/weights.pt"


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path / "source" / NAME
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")
    monkeypatch.setattr(download_weights, "expected", lambda: {NAME: hashlib.sha256(b"weights").hexdigest()})
    return tmp_path / "source"


def test_weights_are_put_in_their_place(source, tmp_path):
    download_weights.get_weights(source, tmp_path / "runs")
    assert (tmp_path / "runs" / NAME).read_bytes() == b"weights"
    download_weights.get_weights(tmp_path / "nowhere", tmp_path / "runs")  # nothing is fetched twice


def test_other_weights_are_refused_and_not_copied(source, tmp_path):
    (source / NAME).write_bytes(b"other")
    with pytest.raises(SystemExit, match="not the tested file"):
        download_weights.get_weights(source, tmp_path / "runs")
    assert not (tmp_path / "runs" / NAME).exists()


def test_own_weights_are_never_overwritten(source, tmp_path):
    own = tmp_path / "runs" / NAME
    own.parent.mkdir(parents=True)
    own.write_bytes(b"own")
    with pytest.raises(SystemExit, match="not the tested file"):
        download_weights.get_weights(source, tmp_path / "runs")
    assert own.read_bytes() == b"own"


def test_the_paths_are_those_of_the_demo():
    final, wanted = download_weights.load_config("final_test"), download_weights.load_config("weights")
    assert wanted["policy"] == f"{final['run']}/checkpoints/step_{final['step']:06d}.pt"
    assert set(download_weights.expected()) == {wanted["policy"], wanted["reader"]}
