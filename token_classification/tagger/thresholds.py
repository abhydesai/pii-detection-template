"""Chooses, for each class, the lowest score a predicted span must have."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from token_classification.records import Record, Span
from token_classification.scoring.metrics import Counts


@dataclass(frozen=True)
class Threshold:
    """A class's threshold, with its F1 on the development records."""

    score: float  # a span with this score is kept
    development_f1: float
    development_f1_without: float


def choose_thresholds(
    records: Sequence[Record],
    predictions: Sequence[Sequence[Span]],
    classes: Sequence[str],
) -> dict[str, Threshold]:
    """Return the threshold with the best F1 for each class that has a labelled span.

    The values tried are 0, which keeps every span, and the middle between each two
    neighbouring scores. A value between two scores does not turn on how the last digit of
    a score was rounded.
    """
    chosen = {}
    for label in classes:
        labelled = {
            (record.id, span.start, span.end)
            for record in records
            for span in record.spans or ()
            if span.label == label
        }
        if labelled:
            found = [
                (span.score or 0.0, (record.id, span.start, span.end) in labelled)
                for record, spans in zip(records, predictions, strict=True)
                for span in spans
                if span.label == label
            ]
            chosen[label] = _choose(found, len(labelled))
    return chosen


def keep_above(spans: Sequence[Span], thresholds: Mapping[str, Threshold]) -> list[Span]:
    """Return the spans that reach their class's threshold, or whose class has none."""
    return [
        span
        for span in spans
        if span.label not in thresholds
        or (span.score or 0.0) >= thresholds[span.label].score
    ]


def _choose(found: Sequence[tuple[float, bool]], labelled: int) -> Threshold:
    """Return the lowest of the values with the best F1.

    `found` holds each predicted span's score and whether it is right.
    """
    right = sum(is_right for _, is_right in found)
    kept = len(found)
    without = best = _f1(right, kept, labelled)
    threshold = 0.0
    ascending = sorted(found)
    for (score, is_right), (above, _) in pairwise(ascending):
        right -= is_right
        kept -= 1
        f1 = _f1(right, kept, labelled)
        if above > score and f1 > best:
            threshold, best = (score + above) / 2, f1
    return Threshold(threshold, best, without)


def _f1(right: int, predicted: int, labelled: int) -> float:
    return Counts(right, predicted - right, labelled - right).ratios()["f1"] or 0.0
