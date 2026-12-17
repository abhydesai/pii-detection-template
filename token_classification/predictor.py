"""What a predictor is, and how the one a use case names is loaded."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from token_classification.records import Record, Span
from token_classification.use_case import UseCase, load_function


class Predictor(Protocol):
    """Finds the spans of records. It reads a record's text and question only."""

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the spans of each record, in the records' order."""
        ...


class Fit(Protocol):
    """Trains a predictor on records, before it is loaded."""

    def __call__(
        self,
        train: Sequence[Record],
        development: Sequence[Record],
        settings: Mapping[str, Any],
        classes: Sequence[str],
        folder: Path,
    ) -> Sequence[float]:
        """Train on the records and write everything a load needs into the folder.

        Returns the training loss of each epoch, or an empty list for a fit without one.
        """
        ...


def load_predictor(
    use_case: UseCase, use_case_folder: Path, fitted: Path | None
) -> Predictor:
    """Return the predictor the settings name, from its fitted folder if it has one."""
    load = load_function(use_case.predictor.load, use_case_folder)
    return load(fitted, use_case.predictor.settings, use_case.classes)
