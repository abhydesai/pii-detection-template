"""Sums the counts of the records and gives each ratio a 95% interval by resampling."""

import random
import statistics
from collections.abc import Callable, Mapping, Sequence

from token_classification.records import Record, Span
from token_classification.scoring.metrics import Counts, Metrics, RatioName
from token_classification.use_case import UseCase

_SEED = 1
# A ratio that is `None` in more than this share of the resamples gets no interval.
_MOST_WITHOUT_A_VALUE = 0.05

ClassCounts = Mapping[str, Counts]


def score_records(
    records: Sequence[Record],
    predictions: Mapping[str, Sequence[Span]],
    use_case: UseCase,
    count: Callable[[Sequence[Span], Sequence[Span]], ClassCounts],
) -> Metrics:
    """Return the scores of the records, each counted by `count`, with their intervals."""
    groups: dict[tuple[str, str], dict[str, Counts]] = {}
    for record in records:
        totals = groups.setdefault(
            record.group_key, dict.fromkeys(use_case.classes, Counts())
        )
        for label, counts in count(record.spans or (), predictions[record.id]).items():
            totals[label] += counts
    units = list(groups.values())
    scores = Metrics(_add(units, use_case.classes))
    resamples = use_case.evaluation.resamples
    return Metrics(scores.classes, find_intervals(units, use_case.classes, resamples))


def find_intervals(
    units: Sequence[ClassCounts], classes: Sequence[str], resamples: int
) -> dict[RatioName, tuple[float, float] | None]:
    """Return each ratio's interval, or `None` where there is too little to make one.

    One unit alone always gives the same resample, so it gives no interval. A macro mean
    has none when a class in it has none, since its resamples average different classes.
    """
    dice = random.Random(_SEED)
    values: dict[RatioName, list[float]] = {}
    for _ in range(resamples):
        drawn = Metrics(_add(dice.choices(units, k=len(units)) if units else [], classes))
        for name, value in drawn.ratios().items():
            values.setdefault(name, []).extend([] if value is None else [value])
    needed = (1 - _MOST_WITHOUT_A_VALUE) * resamples
    intervals = {
        name: _middle_95(found) if len(units) > 1 and len(found) >= needed else None
        for name, found in values.items()
    }
    for name, value in Metrics(_add(units, classes)).ratios().items():
        if name[0] == "classes" and value is not None and intervals[name] is None:
            intervals["macro", name[-1]] = None
    return intervals


def _middle_95(values: Sequence[float]) -> tuple[float, float]:
    cuts = statistics.quantiles(values, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def _add(units: Sequence[ClassCounts], classes: Sequence[str]) -> dict[str, Counts]:
    return {
        label: Counts(
            sum(unit[label].true_positives for unit in units),
            sum(unit[label].false_positives for unit in units),
            sum(unit[label].false_negatives for unit in units),
        )
        for label in classes
    }
