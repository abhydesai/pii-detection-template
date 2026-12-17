"""Scores spans by character: how much of the labelled text is covered, by class."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from token_classification.records import Record, Span
from token_classification.scoring.intervals import score_records
from token_classification.scoring.metrics import Counts, Metrics
from token_classification.use_case import UseCase


def score(
    records: Sequence[Record],
    predictions: Mapping[str, Sequence[Span]],
    use_case: UseCase,
    records_folder: Path,
) -> Metrics:
    """Score the characters of the predictions against those of the records' spans."""
    return score_records(records, predictions, use_case, count)


def count(labelled: Sequence[Span], predicted: Sequence[Span]) -> dict[str, Counts]:
    """Return the counts of one record by class, for the classes that are in it.

    Neither list has spans that overlap, as the contract says, so the characters two
    spans share are counted once.
    """
    counts = {}
    for label in {span.label for span in (*labelled, *predicted)}:
        right = [span for span in labelled if span.label == label]
        found = [span for span in predicted if span.label == label]
        shared = sum(
            max(0, min(a.end, b.end) - max(a.start, b.start))
            for a in right
            for b in found
        )
        counts[label] = Counts(
            true_positives=shared,
            false_positives=sum(span.end - span.start for span in found) - shared,
            false_negatives=sum(span.end - span.start for span in right) - shared,
        )
    return counts
