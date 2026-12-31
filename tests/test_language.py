import re
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")

from rivet.language import PARTS, Instruction, SentenceBook, normalized
from rivet.language.keywords import KeywordMatcher
from rivet.language.reader import REFUSE, CommandReader, ReaderGroup, ReaderNetwork, labels_of
from rivet.language.training import group_of, mean_share, sampling_weights, score, with_variants
from rivet.tasks import Command, load_layout

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


CONFIG = load("language")
LAYOUT = load_layout(load("tasks"))
BOOK = SentenceBook(CONFIG, LAYOUT)
SENTENCES = {part: BOOK.sentences(part) for part in PARTS}


def names_in(kind):
    return [form for part in CONFIG["objects"][kind].values() for name in part for form in name]


def test_there_are_29_commands():
    commands = BOOK.commands()
    assert len(commands) == len(set(commands)) == 10 + 4 * 2 + 10 + 1


@pytest.mark.parametrize("part", PARTS)
def test_every_command_and_refusals_are_in_every_part(part):
    assert {s.command for s in SENTENCES[part]} == {*BOOK.commands(), None}


def test_no_sentence_and_no_wording_is_in_two_parts():
    for one, other in (("training", "validation"), ("training", "held_back"), ("validation", "held_back")):
        assert not {normalized(s.text) for s in SENTENCES[one]} & {normalized(s.text) for s in SENTENCES[other]}
        assert not {normalized(s.wording) for s in SENTENCES[one]} & {normalized(s.wording) for s in SENTENCES[other]}


def test_names_of_validation_and_test_are_not_in_training():
    training = [f" {normalized(s.text)} " for s in SENTENCES["training"]]
    for entry in (*CONFIG["objects"].values(), *CONFIG["bins"].values()):
        for part in ("validation", "held_back"):
            for name in entry[part]:
                for form in [name] if isinstance(name, str) else name:
                    if form != "pliers":  # the plural of plier is a usual name
                        assert not any(f" {normalized(form)} " in text for text in training), form


@pytest.mark.parametrize("part", PARTS)
def test_no_sentence_has_two_meanings(part):
    meanings = {}
    for sentence in (*BOOK._commands(part), *BOOK._refused(part)):
        assert meanings.setdefault(normalized(sentence.text), sentence.command) == sentence.command, sentence.text


def test_no_name_stands_for_two_objects():
    names = [normalized(name) for kind in LAYOUT.homes for name in set(names_in(kind))]
    assert len(names) == len(set(names))


def test_held_back_objects_are_never_named():
    texts = [s.text for part in PARTS for s in SENTENCES[part]] + [s.text for s in BOOK.function_sentences()]
    assert not [text for text in texts if re.search(r"\b(marker|pens?|bearings?|sensor)\b", text.lower())]


def test_sentences_are_complete_and_well_formed():
    for sentence in (s for part in PARTS for s in SENTENCES[part]):
        text = sentence.text
        assert text[0].isupper() and text[-1] in ".?" and not set("{}") & set(text) and "  " not in text, text
        wrong = r"\b[Aa] ([aeio]|Allen)|\ba (combination |gripping )?pliers\b|(?<!pair of )pliers is\b"
        assert not re.search(wrong, text), text


def test_left_and_right_match_the_command():
    for sentence in (s for part in PARTS for s in SENTENCES[part] if s.command and s.command.task == "sort"):
        side, other = ("left", "right") if sentence.command.place == "left_bin" else ("right", "left")
        words = normalized(sentence.text).split()
        assert {side, f"{side}most"} & set(words) and not {other, f"{other}most"} & set(words), sentence.text


def test_new_combinations_can_be_left_out():
    pairs = BOOK.new_combinations()
    assert pairs
    kept = {s.command for s in BOOK.sentences("training", without=pairs) if s.command}
    assert {(c.kind, c.place) for c in set(BOOK.commands()) - kept} == set(pairs)
    for kind, place in pairs:
        assert any(c.task == "sort" and c.kind == kind for c in kept)
        assert any(c.task == "sort" and c.place == place for c in kept)


def test_function_sentences_name_no_object():
    sentences = BOOK.function_sentences()
    assert {s.command.kind for s in sentences} == set(LAYOUT.homes)
    names = {normalized(name) for kind in LAYOUT.homes for name in names_in(kind)}
    for sentence in sentences:
        assert not [name for name in names if f" {name} " in f" {normalized(sentence.text)} "], sentence.text


@pytest.mark.parametrize("part", PARTS)
def test_contrast_pairs_differ_only_in_one_name(part):
    pairs = BOOK.contrast_pairs(part)
    assert any(a.command.task == "sort" for a, _ in pairs) and any(a.command.task == "fetch" for a, _ in pairs)
    for one, other in pairs:
        assert one.command != other.command and one.command.task == other.command.task
        assert one.wording == other.wording and one.text != other.text


def test_config_must_match_the_bench():
    with pytest.raises(ValueError):
        SentenceBook({**CONFIG, "objects": {"hammer": {}}}, LAYOUT)


READER = load("reader")
MATCHER = KeywordMatcher(READER["keywords"], CONFIG, LAYOUT)


@pytest.mark.parametrize(
    "text, command",
    [
        ("Hand me the screwdriver.", Command("fetch", "screwdriver", "hand_over_zone")),
        ("Put all the screws in the left bin.", Command("sort", "screw", "left_bin")),
        ("Place the circuit board in the bin on the right.", Command("sort", "pcb", "right_bin")),
        ("Tidy up the bench.", Command("tidy")),
        ("Put the pliers away.", Command("tidy", "pliers")),
        ("Don't touch the pliers.", None),
        ("Put the glass in the left bin.", None),
        ("Put the nuts in the bin.", None),
        ("Hand me the hammer.", None),
        ("Give me the nut and the screw.", None),
    ],
)
def test_keyword_matcher(text, command):
    assert MATCHER.read(text) == command


def test_refusing_depends_on_the_object_and_not_on_the_wording():
    """A wording that is only ever refused in training teaches the reader to refuse the wording itself."""
    assert set(CONFIG["no_command"]["not_sortable"]["training"]) <= set(CONFIG["sort"]["training"])


def test_labels_leave_out_what_a_sentence_does_not_say():
    kinds = list(LAYOUT.homes)
    assert labels_of(None, LAYOUT) == (REFUSE, -100, -100)
    assert labels_of(Command("tidy"), LAYOUT) == (2, len(kinds), -100)
    assert labels_of(Command("tidy", "nut"), LAYOUT) == (2, kinds.index("nut"), -100)
    assert labels_of(Command("fetch", "nut", "hand_over_zone"), LAYOUT) == (0, kinds.index("nut"), -100)
    assert labels_of(Command("sort", "nut", "right_bin"), LAYOUT) == (1, kinds.index("nut"), 1)


def test_every_command_gets_its_share_of_the_training():
    sentences = SENTENCES["training"]
    weights = sampling_weights(sentences, 0.25)
    share = {}
    for sentence, weight in zip(sentences, weights):
        share[sentence.command] = share.get(sentence.command, 0) + weight
    assert share[None] == pytest.approx(0.25) and share[Command("tidy")] == pytest.approx(0.125)
    assert share[Command("tidy", "nut")] == pytest.approx(0.0125)
    assert share[Command("fetch", "nut", "hand_over_zone")] == pytest.approx(0.025)
    assert share[Command("sort", "nut", "left_bin")] == pytest.approx(0.25 / 8)


def test_variants_keep_the_command_and_limit_every_wording():
    sentences = SENTENCES["training"]
    found = with_variants(sentences, CONFIG["around"], 3, 0)
    assert found == with_variants(sentences, CONFIG["around"], 3, 0)
    counts, commands = {}, {normalized(s.text): s.command for s in sentences}
    for plain, changed in zip(found[::2], found[1::2]):
        assert (plain.command, plain.wording) == (changed.command, changed.wording)
        assert normalized(plain.text) in normalized(changed.text)
        assert commands.get(normalized(changed.text), changed.command) == changed.command, changed.text
        group = plain.wording, group_of(plain.command)
        counts[group] = counts.get(group, 0) + 1
    assert set(counts) == {(s.wording, group_of(s.command)) for s in sentences} and max(counts.values()) == 3


def test_short_remarks_get_no_small_words():
    """`Clear.` is refused, but `Clear, please.` is a command."""
    refused = [Instruction("Clear.", None, "Clear.")] * 50
    assert {s.text for s in with_variants(refused, CONFIG["around"], 50, 0)} == {"Clear.", "Clear"}


def test_a_bare_name_is_a_command():
    """The owner's decision: naming an object is asking for it. Naming something else is refused."""
    readings = {normalized(s.text): s.command for s in SENTENCES["training"]}
    for text in ("nut", "the nut"):
        assert readings[text] == Command("fetch", "nut", "hand_over_zone")
    assert readings["hammer"] is None and readings["the hammer"] is None and readings["not the nut"] is None


def test_padding_does_not_change_the_answer():
    torch.manual_seed(0)
    for vectors in ("words", "both"):
        network = ReaderNetwork(vectors, 16, 0.0, 10, 2).eval()
        words = torch.randn(1, 5, 384)
        longer = torch.cat([words, torch.randn(1, 3, 384)], 1)
        real = torch.tensor([[True] * 5 + [False] * 3])
        for short, padded in zip(network(words, real[:, :5]), network(longer, real)):
            torch.testing.assert_close(short, padded)


def test_a_group_gives_the_mean_answer():
    torch.manual_seed(0)
    networks = [ReaderNetwork("both", 16, 0.0, 10, 2).eval() for _ in range(3)]
    given = torch.randn(4, 6, 384), torch.ones(4, 6, dtype=torch.bool)
    answers = [network(*given) for network in networks]
    for number, scores in enumerate(ReaderGroup(networks)(*given)):
        mean = sum(answer[number].softmax(-1) for answer in answers) / 3
        torch.testing.assert_close(scores.softmax(-1), mean)


class FixedAnswers(torch.nn.Module):
    """Stands in for a trained network."""

    def __init__(self, task, kind, place, strength):
        super().__init__()
        rows = zip((task, kind, place), (4, len(LAYOUT.homes) + 1, len(LAYOUT.bins)))
        self.scores = [strength * torch.eye(size)[number][None] for number, size in rows]

    def forward(self, vectors, real):
        return self.scores


def decide(*answer, strength=20.0):
    reader = CommandReader(FixedAnswers(*answer, strength), None, "words", LAYOUT, 0.7)
    return reader.decide(torch.zeros(1, 1, 384), torch.ones(1, 1, dtype=torch.bool))[0]


def test_reader_refuses_what_is_unclear_or_impossible():
    kinds = list(LAYOUT.homes)
    nut, glass = kinds.index("nut"), kinds.index("drinking_glass")
    assert decide(1, nut, 0).command == Command("sort", "nut", "left_bin")
    assert decide(0, glass, 0).command == Command("fetch", "drinking_glass", "hand_over_zone")
    assert decide(2, nut, 0).command == Command("tidy", "nut")
    assert decide(2, len(kinds), 0).command == Command("tidy")
    assert decide(0, len(kinds), 0).command is None  # one cannot fetch everything
    assert decide(REFUSE, nut, 0).command is None
    assert decide(1, glass, 0).command is None  # no slot for it in a bin
    unsure = decide(1, nut, 0, strength=1.0)
    assert unsure.command is None and unsure.best == Command("sort", "nut", "left_bin") and unsure.confidence < 0.7


def test_scores_count_only_completely_right_commands():
    right = Command("sort", "nut", "left_bin")
    sentences = [Instruction("a", right, "a"), Instruction("b", right, "b"), Instruction("c", None, "c")]
    scores = score(sentences, [right, Command("sort", "nut", "right_bin"), None])
    assert scores == {"fetch": (0, 0), "sort": (1, 2), "tidy": (0, 0), "tidy one kind": (0, 0), "refuse": (1, 1)}
    assert mean_share({"fetch": (1, 2), "sort": (10, 10), "tidy": (0, 1)}) == pytest.approx(0.5)
