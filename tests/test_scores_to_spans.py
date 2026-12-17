"""The encoder's scores become spans, decoded once for the whole record."""

import numpy as np
import pytest

from tests.tiny_tokenizers import KINDS, tiny_tokenizer
from token_classification.records import Record, Span, check_spans
from token_classification.tagger.scores_to_spans import (
    join_window_scores,
    scores_to_spans,
)
from token_classification.tagger.span_tags import tag_names, tag_tokens
from token_classification.tagger.windows import RecordEncoder

CLASSES = ["PERSON", "PLACE"]
TAGS = tag_names(CLASSES)


def scores_of(tags: list[str], high: float = 9.0) -> np.ndarray:
    """Return made-up scores in which each token's tag is the highest."""
    return high * np.eye(len(TAGS))[[TAGS.index(tag) for tag in tags]]


def without_scores(spans: list[Span]) -> list[Span]:
    return [Span(span.start, span.end, span.label) for span in spans]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("question", [None, "Who is named?"])
def test_a_long_text_gives_back_its_spans_across_every_window_edge(
    kind: str, question: str | None
) -> None:
    word = "Oslo Bergen "  # spans of two words, end to end, so every edge cuts one
    text = "Ann  Lee, " + word * 60 + "\U0001f469\u200d\U0001f467 Cafe\u0301"
    first = len("Ann  Lee, ")
    places = [
        Span(start, start + len(word) - 1, "PLACE")
        for start in range(first, first + 60 * len(word), len(word))
    ]
    spans = [Span(0, 8, "PERSON"), *places, Span(len(text) - 5, len(text), "PLACE")]
    encoded = RecordEncoder(tiny_tokenizer(kind), 40, 8).encode(
        Record("a", text, question)
    )
    tags, lost = tag_tokens(text, spans, encoded.offsets)
    assert lost == 0
    assert len(encoded.windows) > 5

    by_token = scores_of(tags)
    window_scores = []
    for window in encoded.windows:
        # Padding, the question and the tokens another window counts all score wrongly.
        scores = np.tile(scores_of(["B-PERSON"]), (40, 1))
        counted = by_token[window.counted.start : window.counted.stop]
        scores[window.counted_positions] = counted
        window_scores.append(scores)
    joined = join_window_scores(encoded, window_scores)
    found = scores_to_spans(text, encoded.offsets, joined, TAGS)
    assert without_scores(found) == spans


@pytest.mark.parametrize(
    ("tags", "spans"),
    [
        (["O", "I-PLACE", "I-PLACE"], [Span(4, 12, "PLACE")]),  # a stray I- starts one
        (["B-PLACE", "I-PERSON", "O"], [Span(0, 3, "PLACE"), Span(4, 7, "PERSON")]),
        (["B-PLACE", "B-PLACE", "O"], [Span(0, 3, "PLACE"), Span(4, 7, "PLACE")]),
        (["I-PLACE", "O", "I-PLACE"], [Span(0, 3, "PLACE"), Span(8, 12, "PLACE")]),
        (["O", "O", "O"], []),
    ],
)
def test_tags_become_spans(tags: list[str], spans: list[Span]) -> None:
    offsets = [(0, 3), (3, 7), (7, 12)]  # each with the space before its word
    found = scores_to_spans("Ann Lee Oslo", offsets, scores_of(tags), TAGS)
    assert without_scores(found) == spans


def test_a_span_of_whitespace_alone_is_left_out() -> None:
    offsets = [(0, 1), (1, 2), (2, 2), (3, 4)]
    scores = scores_of(["O", "B-PLACE", "I-PLACE", "O"])
    assert scores_to_spans("a  b", offsets, scores, TAGS) == []


def test_tokens_of_one_character_do_not_give_overlapping_spans() -> None:
    text = "\U0001f469Ann"
    offsets = [(0, 1), (0, 1), (0, 1), (1, 4)]
    scores = scores_of(["B-PLACE", "B-PLACE", "B-PERSON", "I-PERSON"])
    found = scores_to_spans(text, offsets, scores, TAGS)
    check_spans("a", text, found, CLASSES)
    assert without_scores(found) == [Span(0, 1, "PLACE"), Span(1, 4, "PERSON")]


def test_tokens_of_one_letter_without_spaces_do_not_give_overlapping_spans() -> None:
    scores = scores_of(["B-PLACE", "B-PERSON", "I-PERSON"])
    found = scores_to_spans("\u6771\u4eac", [(0, 1), (0, 1), (1, 2)], scores, TAGS)
    assert without_scores(found) == [Span(0, 1, "PLACE"), Span(1, 2, "PERSON")]


def test_a_word_an_earlier_span_holds_is_not_in_the_score() -> None:
    # The columns are O, B-PERSON, I-PERSON, B-PLACE, I-PLACE.
    by_token = [[0, 0, 0, 1, 0], [0.1, 0.5, 0, 0.4, 0], [0.1, 0, 0.9, 0, 0]]
    scores = np.log(np.array(by_token) + 1e-12)
    found = scores_to_spans("\u6771\u4eac", [(0, 1), (0, 1), (1, 2)], scores, TAGS)
    assert without_scores(found) == [Span(0, 1, "PLACE"), Span(1, 2, "PERSON")]
    assert found[1].score == pytest.approx(0.9)
    # The same with a space that the second token holds too.
    found = scores_to_spans("\u6771 \u4eac", [(0, 1), (0, 2), (2, 3)], scores, TAGS)
    assert without_scores(found) == [Span(0, 1, "PLACE"), Span(2, 3, "PERSON")]
    assert found[1].score == pytest.approx(0.9)


def test_a_span_takes_in_the_voicing_mark_of_half_width_katakana() -> None:
    scores = scores_of(["B-PLACE", "O", "O"])
    found = scores_to_spans("\uff76\uff9e\uff85", [(0, 1), (1, 2), (2, 3)], scores, TAGS)
    assert without_scores(found) == [Span(0, 2, "PLACE")]


def test_a_token_of_whitespace_does_not_end_a_span() -> None:
    offsets = [(0, 3), (4, 4), (5, 8)]
    scores = scores_of(["B-PERSON", "O", "I-PERSON"])
    found = scores_to_spans("Ann  Lee", offsets, scores, TAGS)
    assert without_scores(found) == [Span(0, 8, "PERSON")]


def test_a_tie_gives_no_span_against_o_and_goes_on_with_the_span_before() -> None:
    # The columns are O, B-PERSON, I-PERSON, B-PLACE, I-PLACE.
    probabilities = [[0.5, 0.5, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0.5, 0.5, 0, 0]]
    scores = np.log(np.array(probabilities) + 1e-30)
    found = scores_to_spans("Mr Ann Lee", [(0, 2), (3, 6), (7, 10)], scores, TAGS)
    assert without_scores(found) == [Span(3, 10, "PERSON")]


def test_a_stray_tag_starts_a_span_of_a_class_named_o() -> None:
    found = scores_to_spans("Ann", [(0, 3)], np.array([[0, 0, 9.0]]), tag_names(["O"]))
    assert without_scores(found) == [Span(0, 3, "O")]


def test_the_name_of_a_class_does_not_change_where_its_spans_end() -> None:
    scores = 9.0 * np.eye(3)[[1, 2]]
    for name in ("", "O", "B-I"):
        found = scores_to_spans("Ann Lee", [(0, 3), (4, 7)], scores, tag_names([name]))
        assert without_scores(found) == [Span(0, 7, name)]


def test_a_word_is_decided_whole_from_the_mean_of_its_tokens() -> None:
    offsets = [(0, 3), (3, 5), (5, 7), (8, 10)]
    scores = scores_of(["O", "B-PLACE", "I-PLACE", "O"])
    found = scores_to_spans("ROMANIA is", offsets, scores, TAGS)
    assert without_scores(found) == [Span(0, 7, "PLACE")]
    scores = scores_of(["O", "B-PLACE", "O", "O"])
    assert scores_to_spans("ROMANIA is", offsets, scores, TAGS) == []


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_tokenizer_has_its_words_decided_whole(kind: str) -> None:
    text = "in Nolamen today"
    encoded = RecordEncoder(tiny_tokenizer(kind), 40, 8).encode(Record("a", text))
    tags, _ = tag_tokens(text, [Span(3, 10, "PLACE")], encoded.offsets)
    first = tags.index("B-PLACE")
    assert tags.count("I-PLACE") > 1
    tags[first] = "O"
    found = scores_to_spans(text, encoded.offsets, scores_of(tags), TAGS)
    assert without_scores(found) == [Span(3, 10, "PLACE")]


def test_two_touching_spans_of_one_class_stay_two_when_their_words_have_tokens() -> None:
    offsets = [(0, 2), (2, 4), (5, 7), (7, 9), (10, 13)]
    scores = scores_of(["B-PLACE", "I-PLACE", "B-PLACE", "I-PLACE", "I-PLACE"])
    found = scores_to_spans("Oslo Rome Bay", offsets, scores, TAGS)
    assert without_scores(found) == [Span(0, 4, "PLACE"), Span(5, 13, "PLACE")]


def test_the_score_is_the_mean_probability_of_the_class_over_its_words() -> None:
    # The columns are O, B-PERSON, I-PERSON, B-PLACE, I-PLACE.
    by_token = [[0.4, 0.5, 0.1, 0, 0], [0.2, 0.1, 0.7, 0, 0], [0.4, 0, 0.6, 0, 0]]
    by_token.insert(2, [0, 0, 1, 0, 0])  # a token for the second space, which is no word
    scores = np.log(np.array(by_token) + 1e-12) + 3
    offsets = [(0, 2), (2, 3), (4, 4), (5, 8)]
    (span,) = scores_to_spans("Ann  Lee", offsets, scores, TAGS)
    assert span.score == pytest.approx(((0.6 + 0.8) / 2 + 0.6) / 2)


def test_a_text_with_no_tokens_has_no_spans() -> None:
    encoded = RecordEncoder(tiny_tokenizer("wordpiece"), 40, 8).encode(Record("a", " "))
    window_scores = [np.zeros((2, len(TAGS)))]
    joined = join_window_scores(encoded, window_scores)
    assert scores_to_spans(" ", encoded.offsets, joined, TAGS) == []
