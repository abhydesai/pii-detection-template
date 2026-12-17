"""Turns the spans of a text into a BIO tag for each of its tokens."""

from collections.abc import Sequence

from token_classification.records import Span
from token_classification.tagger.words import group_by_word, is_mark

# The voicing marks of half-width katakana, which Unicode has as letters.
_HALF_WIDTH_MARKS = "\uff9e\uff9f"


def tag_names(classes: Sequence[str]) -> list[str]:
    """Return every tag: `O`, then `B-` and `I-` for each class."""
    return ["O", *(f"{prefix}-{name}" for name in classes for prefix in "BI")]


def tag_tokens(
    text: str, spans: Sequence[Span], offsets: Sequence[tuple[int, int]]
) -> tuple[list[str], int]:
    """Return each token's tag, and how many spans the tags cannot give back.

    `offsets` are the characters of each token, in the text's order. A token takes the
    class of the first span it overlaps. One with no characters, which some tokenizers
    make of a second space, is inside a span only when it is strictly between its ends.

    A span is not given back when it holds a part of a word alone, since a word is decided
    whole. Nor is it when `settle_ends` does not make its ends of its tokens': one of them
    is inside a token or on whitespace, or the tokenizer left out a character there.
    """
    in_order = sorted(spans, key=lambda span: span.start)
    held: list[list[int]] = [[] for _ in in_order]  # the tokens of each span
    tags = []
    current = 0
    for token, (start, end) in enumerate(offsets):
        while current < len(in_order) and in_order[current].end <= start:
            current += 1
        if current == len(in_order) or in_order[current].start >= end:
            tags.append("O")
            continue
        tags.append(f"{'I' if held[current] else 'B'}-{in_order[current].label}")
        held[current].append(token)
    groups = group_by_word(text, offsets)
    firsts = {group.start for group in groups}
    lasts = {group.stop - 1 for group in groups}
    lost = 0
    for span, tokens in zip(in_order, held, strict=True):
        if not tokens or tokens[0] not in firsts or tokens[-1] not in lasts:
            lost += 1
            continue
        ends = settle_ends(text, offsets[tokens[0]][0], offsets[tokens[-1]][1])
        lost += ends != (span.start, span.end)
    return tags, lost


def settle_ends(text: str, start: int, end: int) -> tuple[int, int]:
    """Return the stretch of some tokens as a span has it.

    Whitespace at its ends is left out. The marks on the last character, such as an accent
    or a vowel sign, are taken in, since some tokenizers leave them out. The voicing marks
    of half-width katakana are too, whatever character is before them.
    """
    while start < end and text[end - 1].isspace():
        end -= 1
    while start < end and text[start].isspace():
        start += 1
    while start < end < len(text) and (
        is_mark(text[end]) or text[end] in _HALF_WIDTH_MARKS
    ):
        end += 1
    return start, end
