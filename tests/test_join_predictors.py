"""Of spans that overlap one is kept, so the joined spans follow the contract."""

import pytest

from token_classification.join_predictors import join
from token_classification.records import Span


@pytest.mark.parametrize(
    ("first", "second", "kept"),
    [
        ((2, Span(0, 2, "A", 0.1)), (1, Span(1, 9, "B", 0.9)), 0),  # the priority
        ((1, Span(0, 9, "A", 0.1)), (1, Span(1, 3, "B", 0.9)), 1),  # then the score
        ((1, Span(0, 9, "A")), (1, Span(1, 3, "B", 0.0)), 1),  # no score comes last
        ((1, Span(0, 3, "A", 0.5)), (1, Span(1, 9, "B", 0.5)), 1),  # then the length
        ((1, Span(0, 3, "A", 0.5)), (1, Span(2, 5, "B", 0.5)), 0),  # then the start
    ],
)
def test_one_of_two_spans_that_overlap_is_kept(
    first: tuple[int, Span], second: tuple[int, Span], kept: int
) -> None:
    both = [first, second]
    assert join(both) == [both[kept][1]]
    assert join(reversed(both)) == [both[kept][1]]


def test_spans_that_touch_or_overlap_only_a_dropped_span_are_all_kept() -> None:
    spans = [Span(6, 9, "A", 0.7), Span(2, 7, "B", 0.5), Span(0, 3, "A", 0.6)]
    touching = Span(3, 6, "B", 0.1)
    assert join((0, span) for span in [*spans, touching]) == [
        spans[2],
        touching,
        spans[0],
    ]
