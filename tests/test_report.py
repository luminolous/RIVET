import csv

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("torch")

from rivet.policy.report import (
    Table,
    TrainingReport,
    comparison_table,
    count_success,
    read_scenes,
    read_table,
    success_range,
)

COLUMNS = ("seed", "task", "kind", "success", "cause")
SCENES = [
    (1, "fetch", "nut", True, ""),
    (2, "fetch", "nut", False, "collision"),
    (3, "fetch", "pcb", True, ""),
    (4, "sort", "nut", True, ""),
    (5, "tidy", "", True, ""),
    (6, "tidy", "", False, "not placed"),
    (7, "tidy", "", False, "collision"),
]


@pytest.fixture
def scenes(tmp_path):
    path = tmp_path / "scenes.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([COLUMNS, *SCENES])
    return read_scenes(path)


def test_success_counts_match_the_file(scenes):
    assert count_success(scenes, "task") == {("fetch",): (2, 3), ("sort",): (1, 1), ("tidy",): (1, 3)}


def test_scenes_without_a_named_object_are_not_counted_per_object(scenes):
    counts = count_success(scenes, "task", "kind")
    assert counts == {("fetch", "nut"): (1, 2), ("fetch", "pcb"): (1, 1), ("sort", "nut"): (1, 1)}


def test_failure_table_adds_up(scenes):
    table = TrainingReport.failure_table(None, scenes)
    assert table.header == ["Cause", "Fetch", "Sort", "Tidy"]
    assert table.rows == [["collision", 1, 0, 1], ["not placed", 0, 0, 1], ["all failures", 1, 0, 2]]


def test_comparison_table():
    result = {"solved": 9, "scenes": 10, "range": [0.596, 0.982], "time_s": 8.66, "jerk_rms": 39.3, "jerk_99": 191.8}
    table = comparison_table({"methods": {"policy": {"fetch": result}}})
    assert table.rows == [["policy, fetch", "9 of 10", "60 to 98%", "8.7", "39", "192"]]
    assert len(table.header) == len(table.rows[0])


def test_success_range():
    low, high = success_range(90, 100)
    assert low == pytest.approx(0.8256, abs=1e-3) and high == pytest.approx(0.9448, abs=1e-3)
    assert success_range(20, 20)[1] == pytest.approx(1.0) and success_range(20, 20)[0] < 0.9
    assert success_range(0, 20)[0] == pytest.approx(0.0)


def test_log_columns(tmp_path):
    path = tmp_path / "training.csv"
    path.write_text("step,loss\n50,0.5\n100,0.25\n", encoding="utf-8")
    log = read_table(path)
    np.testing.assert_array_equal(log["step"], [50, 100])
    np.testing.assert_array_equal(log["loss"], [0.5, 0.25])


def test_tables_escape_their_text():
    text = Table(["Name", "Value"], [["a < b", 1]])._repr_html_()
    assert "a &lt; b" in text and text.count("<tr>") == 2
