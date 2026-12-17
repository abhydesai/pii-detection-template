"""Spans become tags by the characters of the tokens, for every kind of tokenizer."""

import pytest

from tests.tiny_tokenizers import KINDS, tiny_tokenizer
from token_classification.records import Span
from token_classification.tagger.span_tags import tag_names, tag_tokens


def spans_of(text: str, *marked: tuple[str, str]) -> list[Span]:
    """Return a span for each stretch, looked up from the end of the one before."""
    spans, after = [], 0
    for stretch, label in marked:
        start = text.index(stretch, after)
        after = start + len(stretch)
        spans.append(Span(start, after, label))
    return spans


def test_every_class_has_its_two_tags_after_o() -> None:
    names = ["O", "B-PERSON", "I-PERSON", "B-PLACE", "I-PLACE"]
    assert tag_names(["PERSON", "PLACE"]) == names


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "marked",
    [
        ("Ann  Lee lives in Oslo.", ("Ann  Lee", "PERSON"), ("Oslo", "PLACE")),
        ("Café Zoë\r\nin Ålesund", ("Café Zoë", "PLACE")),
        ("Call \U0001f469‍\U0001f467 Ann Lee!", ("Ann Lee", "PERSON")),
        ("גר בעיר אוסלו.", ("אוסלו", "PLACE")),
    ],
)
def test_a_span_of_whole_words_is_given_back(kind: str, marked: tuple) -> None:
    text, *stretches = marked
    spans = spans_of(text, *stretches)
    offsets = tiny_tokenizer(kind).encode(text, add_special_tokens=False).offsets
    tags, lost = tag_tokens(text, spans, offsets)

    assert lost == 0
    starts = [tag[2:] for tag in tags if tag.startswith("B-")]
    assert starts == [label for _, label in stretches]
    for tag, (start, end) in zip(tags, offsets, strict=True):
        if not text[start:end].strip():
            continue  # a token of whitespace alone can be on either side
        inside = [span for span in spans if start < span.end and end > span.start]
        assert tag[2:] == (inside[0].label if inside else "")


@pytest.mark.parametrize(
    "word", ["Zoe\u0308", "\u0915\u093e", "\u0e17\u0e35\u0e48", "\u2764\ufe0f"]
)
def test_a_span_takes_in_the_marks_a_tokenizer_leaves_out(word: str) -> None:
    text = f"{word} Lee"
    bare = len(word.rstrip("\u0308\u093e\u0e35\u0e48\ufe0f"))
    offsets = [(0, bare), (len(word) + 1, len(text))]
    tags, lost = tag_tokens(text, [Span(0, len(word), "NAME")], offsets)
    assert (tags, lost) == (["B-NAME", "O"], 0)


def test_two_touching_spans_of_one_class_stay_two() -> None:
    spans = [Span(0, 3, "NAME"), Span(3, 5, "NAME")]
    tags, lost = tag_tokens("12/34", spans, [(0, 2), (2, 3), (3, 5)])
    assert (tags, lost) == (["B-NAME", "I-NAME", "B-NAME"], 0)


@pytest.mark.parametrize("span", [Span(0, 4, "NAME"), Span(4, 6, "NAME")])
def test_a_span_of_a_part_of_a_word_is_counted_as_lost(span: Span) -> None:
    _, lost = tag_tokens("AnnaBo", [span], [(0, 4), (4, 6)])
    assert lost == 1


def test_a_token_with_no_characters_does_not_break_a_span() -> None:
    offsets = [(0, 3), (4, 4), (5, 8), (8, 8)]
    tags, lost = tag_tokens("Ann  Lee", [Span(0, 8, "NAME")], offsets)
    assert (tags, lost) == (["B-NAME", "I-NAME", "I-NAME", "O"], 0)


@pytest.mark.parametrize(
    ("spans", "tags", "lost"),
    [
        ([Span(0, 2, "A")], ["B-A", "O"], 1),  # ends inside the first token
        ([Span(6, 8, "A")], ["O", "B-A"], 1),  # starts inside the second
        ([Span(0, 2, "A"), Span(2, 8, "A")], ["B-A", "B-A"], 2),  # share the first
        ([Span(0, 1, "A"), Span(1, 3, "B")], ["B-A", "O"], 2),  # both in one token
        ([Span(0, 5, "A")], ["B-A", "O"], 1),  # ends on the space
        ([Span(8, 9, "A")], ["O", "O"], 1),  # on a character with no token
    ],
)
def test_a_span_the_tags_cannot_give_back_is_counted(
    spans: list[Span], tags: list[str], lost: int
) -> None:
    assert tag_tokens("Anna Lee‍", spans, [(0, 4), (5, 8)]) == (tags, lost)
