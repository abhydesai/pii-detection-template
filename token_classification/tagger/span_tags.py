"""Turns the spans of a text into a BIO tag for each of its tokens."""

import unicodedata
from collections.abc import Sequence

from token_classification.records import Span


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

    A span is not given back when `settle_ends` does not make its ends of its tokens': one
    of them is inside a word's token or on whitespace, or the tokenizer left out a
    character there.
    """
    in_order = sorted(spans, key=lambda span: span.start)
    covered: list[tuple[int, int] | None] = [None] * len(in_order)
    tags = []
    current = 0
    for start, end in offsets:
        while current < len(in_order) and in_order[current].end <= start:
            current += 1
        if current == len(in_order) or in_order[current].start >= end:
            tags.append("O")
            continue
        before = covered[current]
        tags.append(f"{'I' if before else 'B'}-{in_order[current].label}")
        covered[current] = (before[0] if before else start, end)
    lost = sum(
        found is None or settle_ends(text, *found) != (span.start, span.end)
        for span, found in zip(in_order, covered, strict=True)
    )
    return tags, lost


def settle_ends(text: str, start: int, end: int) -> tuple[int, int]:
    """Return the stretch of some tokens as a span has it.

    Whitespace at its ends is left out. The marks on the last character, such as an accent
    or a vowel sign, are taken in, since some tokenizers leave them out.
    """
    while start < end and text[end - 1].isspace():
        end -= 1
    while start < end and text[start].isspace():
        start += 1
    while start < end < len(text) and unicodedata.category(text[end]) == "Mn":
        end += 1
    return start, end
