from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("torch")

from rivet.policy.results import ResultsPage, count_causes, of, read_checks, read_groups, spread, table

REPOSITORY = Path(__file__).resolve().parents[1]
PAGE = REPOSITORY / "docs" / "results.md"


def test_printed_checks_are_read():
    found = read_checks(
        "targets 200, moved to 200, with contact 0\n"
        "PASS  final hand error            0.010 mm and 0.0025 deg\n"
        "FAIL  reached without collision   190/200 (95.0%)\n"
        "      largest joint jerk          199.8 rad/s^3 (median target 192.0)\n"
    )
    assert found["final hand error"] == [0.01, 0.0025]
    assert found["reached without collision"][:2] == [190, 200]
    assert found["largest joint jerk"][0] == 199.8


def test_printed_tables_are_read():
    found = read_groups(
        "4 groups, 50 scenes each, seed 900\n\n"
        "group                 success   moves\n"
        "tidy, all objects       49/50     500        0\n"
        "    scene 3, tidy: collision (x)\n"
        "succeeded      199/200\n"
        "placed          499/500, error at most 5 mm\n"
    )
    assert found == {"tidy, all objects": ["49/50", "500", "0"]}


def test_small_parts():
    assert of(3, 4) == "3 of 4" and spread(98, 100) == "93 to 99%"
    assert table(["a", "b"], [[1, 2]]) == "| a | b |\n| --- | --- |\n| 1 | 2 |"
    causes = count_causes([{"causes": {"collision": 2}}, {"causes": {"collision": 1, "timeout": 4}}])
    assert causes == Counter({"timeout": 4, "collision": 3})


def test_every_picture_of_the_page_exists():
    text = PAGE.read_text(encoding="utf-8")
    pictures = [part.split(")")[0] for part in text.split("](images/")[1:]]
    assert len(pictures) == 6 and all((PAGE.parent / "images" / name).exists() for name in pictures)


@pytest.mark.skipif(not (REPOSITORY / "outputs" / "new_objects" / "test").exists(), reason="no saved results")
def test_the_page_matches_the_saved_results():
    results, text = ResultsPage(REPOSITORY), PAGE.read_text(encoding="utf-8")
    assert results.refresh(text) == text and text.count("<!-- table: ") == 10
    assert not [name for name, value in results.facts().items() if value not in text]
