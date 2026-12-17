"""Joins the spans of several predictors into spans that do not overlap."""

import math
from bisect import bisect_left
from collections.abc import Iterable

from token_classification.records import Span


def join(spans: Iterable[tuple[int, Span]]) -> list[Span]:
    """Return the spans to keep where some overlap, in the text's order.

    Each span comes with its priority. Of two that overlap, the one with the higher
    priority is kept, then the higher score, the longer one and the earlier start. A span
    with no score comes after those that have one.
    """

    def rank(item: tuple[int, Span]) -> tuple[float, ...]:
        priority, span = item
        score = -math.inf if span.score is None else span.score
        return -priority, -score, span.start - span.end, span.start

    kept: list[Span] = []
    for _, span in sorted(spans, key=rank):
        # What is kept is in order and apart, so only the two neighbours can overlap.
        at = bisect_left(kept, span.start, key=lambda other: other.start)
        after_previous = at == 0 or kept[at - 1].end <= span.start
        before_next = at == len(kept) or span.end <= kept[at].start
        if after_previous and before_next:
            kept.insert(at, span)
    return kept
