"""Links of the public documents, and the numbers of the README against the saved results."""

import re
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
DOCUMENTS = [REPOSITORY / "README.md", *sorted((REPOSITORY / "docs").glob("*.md"))]
README = DOCUMENTS[0].read_text(encoding="utf-8")


def anchors(path):
    """The names that GitHub gives to the headings of a page."""
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    titles = re.findall(r"^#+ (.+)$", text, flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_every_link_leads_somewhere(path):
    text = path.read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:href|src)="([^"]+)"', text):
        if link.startswith("http"):
            continue
        name, _, anchor = link.partition("#")
        target = path.parent / name if name else path
        assert target.exists(), link
        assert not anchor or anchor in anchors(target), link


def test_every_command_of_the_readme_exists():
    scripts = set(re.findall(r"scripts/(\w+\.py)", README))
    assert len(scripts) > 10
    assert not [name for name in scripts if not (REPOSITORY / "scripts" / name).exists()]
    configs = set(re.findall(r"--config (\w+)", README))
    assert not [name for name in configs if not (REPOSITORY / "configs" / f"{name}.yaml").exists()]


def rows(title, text=README):
    """The cells of all table rows that begin with a title, without bold marks."""
    lines = [line.strip("| ").replace("**", "") for line in text.splitlines() if line.startswith("|")]
    return [cells for cells in (re.split(r"\s*\|\s*", line) for line in lines) if cells[0].startswith(title)]


@pytest.mark.skipif(not (REPOSITORY / "outputs" / "new_objects" / "test").exists(), reason="no saved results")
def test_the_numbers_of_the_readme_match_the_saved_results():
    pytest.importorskip("matplotlib")
    pytest.importorskip("torch")
    from rivet.policy.results import ResultsPage, of

    page = ResultsPage(REPOSITORY)
    policy, controller = page.final["methods"]["policy"], page.final["methods"]["controller"]
    goals = [f"{100 * policy[task]['target']:.0f}" for task in ("fetch", "sort", "tidy")]
    third = page.language[-1]["scenes"]["sentence"]
    for task, title in (("fetch", "Fetch one object"), ("sort", "Sort 1 to 3"), ("tidy", "Tidy everything")):
        solved = [policy[task]["solved"], third[task]["solved"], controller[task]["solved"]]
        assert [str(number) for number in solved] in [cells[1:] for cells in rows(title)]
    assert "{} and {}".format(", ".join(goals[:2]), goals[2]) in README

    language = [[cell.replace("**", "") for cell in re.split(r"\s*\|\s*", line.strip("| "))]
                for line in page.language_table().splitlines()[2:]]
    shown = [cells[1:4] for cells in rows("")]
    assert not [cells for cells in language if cells[1:4] not in shown]

    times = [time for task in ("fetch", "sort", "tidy") for time in [page.times_per_object(task)]]
    for values in zip(*times):
        assert f"{min(values):.1f} to {max(values):.1f} s" in README
    tidy = [page.final["methods"]["policy"]["tidy"], *(test["scenes"]["labels"]["tidy"] for test in page.language)]
    assert f"{sum(r['solved'] for r in tidy)} of {sum(r['scenes'] for r in tidy)}" in README
    new = page.new["methods"]["policy"]
    assert of(new["bearing"]["solved"], 50) in README and not new["marker_pen"]["solved"] + new["sensor_board"]["solved"]
