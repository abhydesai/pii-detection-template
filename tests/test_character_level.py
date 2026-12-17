"""The character level counts each position once, however the spans are cut."""

import random
from itertools import pairwise

import pytest

from token_classification.records import Span
from token_classification.scoring.character_level import count
from token_classification.scoring.metrics import Counts

NAME = Span(0, 8, "PERSON")


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ([NAME], {"PERSON": Counts(8, 0, 0)}),
        ([Span(0, 3, "PERSON"), Span(3, 8, "PERSON")], {"PERSON": Counts(8, 0, 0)}),
        ([Span(4, 10, "PERSON")], {"PERSON": Counts(4, 2, 4)}),
        ([Span(8, 9, "PERSON")], {"PERSON": Counts(0, 1, 8)}),
        ([Span(0, 8, "PLACE")], {"PERSON": Counts(0, 0, 8), "PLACE": Counts(0, 8, 0)}),
        ([], {"PERSON": Counts(0, 0, 8)}),
    ],
    ids=["a match", "one span cut in two", "a shift", "touching", "a class", "a miss"],
)
def test_the_counts_of_one_record(
    predicted: list[Span], expected: dict[str, Counts]
) -> None:
    assert count([NAME], predicted) == expected


def random_spans(dice: random.Random) -> list[Span]:
    """Return spans that do not overlap, some of them touching."""
    edges = sorted(dice.sample(range(60), 12))
    cuts = [Span(a, b, dice.choice("AB")) for a, b in pairwise(edges)]
    return [span for span in cuts if dice.random() < 0.6]


def test_the_counts_equal_those_of_marking_every_character() -> None:
    dice = random.Random(1)
    for _ in range(200):
        labelled, predicted = random_spans(dice), random_spans(dice)
        counts = count(labelled, predicted)
        for label in "AB":
            right, found = (
                {i for s in spans if s.label == label for i in range(s.start, s.end)}
                for spans in (labelled, predicted)
            )
            expected = Counts(len(right & found), len(found - right), len(right - found))
            assert counts.get(label, Counts()) == expected
