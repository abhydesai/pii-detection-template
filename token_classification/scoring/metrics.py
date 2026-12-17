"""Counts of right, wrong and missed, and the ratios and totals made from them."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Counts:
    """What a scorer counted. A ratio with nothing under it is `None`, never 0."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        """Return the two counts summed."""
        return Counts(
            self.true_positives + other.true_positives,
            self.false_positives + other.false_positives,
            self.false_negatives + other.false_negatives,
        )

    def ratios(self) -> dict[str, float | None]:
        """Return the precision, the recall and the F1."""
        right = self.true_positives
        predicted = right + self.false_positives
        labelled = right + self.false_negatives
        return {
            "precision": right / predicted if predicted else None,
            "recall": right / labelled if labelled else None,
            "f1": 2 * right / (predicted + labelled) if predicted + labelled else None,
        }


@dataclass(frozen=True)
class Metrics:
    """The counts of each class, and the totals over the classes."""

    classes: Mapping[str, Counts]

    def micro(self) -> Counts:
        """Return the counts summed over the classes."""
        return sum(self.classes.values(), Counts())

    def macro(self) -> dict[str, float | None]:
        """Return the mean of the classes' ratios, leaving out those that are `None`."""
        ratios = [counts.ratios() for counts in self.classes.values()]
        return {
            name: _mean(value for each in ratios if (value := each[name]) is not None)
            for name in Counts().ratios()
        }

    def to_json(self) -> dict[str, Any]:
        """Return what `metrics.json` holds."""
        return {
            "classes": {name: _to_json(counts) for name, counts in self.classes.items()},
            "micro": _to_json(self.micro()),
            "macro": self.macro(),
        }


def _to_json(counts: Counts) -> dict[str, Any]:
    return {
        "true_positives": counts.true_positives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
        **counts.ratios(),
    }


def _mean(values: Iterable[float]) -> float | None:
    listed = list(values)
    return sum(listed) / len(listed) if listed else None
