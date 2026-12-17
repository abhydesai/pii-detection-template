"""Scores spans by exact match: the same start, end and class."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from token_classification.records import Record, Span
from token_classification.scoring.metrics import Counts, Metrics
from token_classification.use_case import UseCase


def score(
    records: Sequence[Record],
    predictions: Mapping[str, Sequence[Span]],
    use_case: UseCase,
    records_folder: Path,
) -> Metrics:
    """Score the predictions against the records' spans."""
    totals = dict.fromkeys(use_case.classes, Counts())
    for record in records:
        for label, counts in count(record.spans or (), predictions[record.id]).items():
            totals[label] += counts
    return Metrics(totals)


def count(labelled: Iterable[Span], predicted: Iterable[Span]) -> dict[str, Counts]:
    """Return the counts of one record by class, for the classes that are in it."""
    right = {(span.label, span.start, span.end) for span in labelled}
    found = {(span.label, span.start, span.end) for span in predicted}
    return {
        label: Counts(
            true_positives=sum(span[0] == label for span in right & found),
            false_positives=sum(span[0] == label for span in found - right),
            false_negatives=sum(span[0] == label for span in right - found),
        )
        for label in {span[0] for span in right | found}
    }
