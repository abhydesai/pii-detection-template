"""Counts of right, wrong and missed, and the ratios and totals made from them."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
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


# Where a ratio stands in `metrics.json`, such as ("classes", "PER", "f1").
type RatioName = tuple[str, ...]


@dataclass(frozen=True)
class Metrics:
    """The counts of each class, the totals over the classes, and their intervals."""

    classes: Mapping[str, Counts]
    intervals: Mapping[RatioName, tuple[float, float] | None] = field(
        default_factory=dict
    )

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

    def ratios(self) -> dict[RatioName, float | None]:
        """Return every ratio of the classes and the totals by its name."""
        scopes: dict[RatioName, dict[str, float | None]] = {
            **{("classes", name): c.ratios() for name, c in self.classes.items()},
            ("micro",): self.micro().ratios(),
            ("macro",): self.macro(),
        }
        return {
            (*scope, name): value
            for scope, ratios in scopes.items()
            for name, value in ratios.items()
        }

    def to_json(self) -> dict[str, Any]:
        """Return what `metrics.json` holds."""
        return {
            "classes": {
                name: asdict(counts) | self._ratios_to_json("classes", name)
                for name, counts in self.classes.items()
            },
            "micro": asdict(self.micro()) | self._ratios_to_json("micro"),
            "macro": self._ratios_to_json("macro"),
        }

    def _ratios_to_json(self, *scope: str) -> dict[str, Any]:
        ratios = {
            name[-1]: value for name, value in self.ratios().items() if name[:-1] == scope
        }
        intervals = {name: self.intervals.get((*scope, name)) for name in ratios}
        return {**ratios, "intervals": intervals}


def _mean(values: Iterable[float]) -> float | None:
    listed = list(values)
    return sum(listed) / len(listed) if listed else None
