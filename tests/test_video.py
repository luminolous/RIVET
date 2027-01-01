import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("torch")
pytest.importorskip("imageio_ffmpeg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_video as video  # noqa: E402

needs_recordings = pytest.mark.skipif(not (video.TEST / "scenes").exists(), reason="no recorded scenes")


def test_motion_is_shown_at_the_stated_speed():
    assert video.recorded_index(1.6, 1, 1000) == 100
    assert video.recorded_index(1.6, 4, 1000) == 400
    assert video.recorded_index(99.0, 1, 1000) == 999


def test_a_sentence_is_complete_when_its_command_appears():
    for sentence in ("Tidy up.", "word " * 30):
        assert video.typed(sentence, 0.0) == ""
        assert video.typed(sentence, video.TYPE_S) == sentence


def test_command_parts():
    assert video.command_parts("fetch hex_key hand_over_zone") == ["fetch", "hex key", "hand-over zone"]


@needs_recordings
def test_the_scenes_ended_as_the_video_says():
    for clip in (*video.CLIPS, video.FAILURE):
        with video.Stage(clip) as stage:
            assert stage.row["told"] == stage.row["intended"]
    with pytest.raises(ValueError, match="did not end"):
        video.Stage(video.Clip("sort", video.FAILURE.seed, 1, "Solved"))


@needs_recordings
def test_the_picture_has_the_size_of_the_video():
    with video.Stage(video.CLIPS[0]) as stage:
        assert stage.picture(0, "Hand me the pliers.").size == video.SIZE
    assert next(video.refuse()).size == next(video.results()).size == video.SIZE
