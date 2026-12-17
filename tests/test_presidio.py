"""Presidio's results become spans of the use case's classes.

Presidio is not installed for the tests. A stand-in gives results of the same shape.
"""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from token_classification.baselines.presidio import PresidioPredictor, load
from token_classification.records import Record, Span
from token_classification.use_case import InvalidSettings

ENTITIES = {"PERSON": "NAME", "LOCATION": "PLACE", "GPE": "PLACE"}


class FixedAnalyzer:
    """Returns the results for a text that were asked for, as Presidio does."""

    def __init__(self, results: dict[str, list[tuple[int, int, str, float]]]) -> None:
        self._results = results

    def analyze(self, text: str, language: str, entities: list[str]) -> Sequence[Any]:
        """Return the text's results of the entity types."""
        assert language == "de"
        return [
            SimpleNamespace(start=start, end=end, entity_type=entity, score=score)
            for start, end, entity, score in self._results[text]
            if entity in entities
        ]


def test_results_become_spans_that_do_not_overlap_under_the_classes_names() -> None:
    results = {
        "Ann Lee, Oslo": [
            (9, 13, "LOCATION", 0.85),
            (9, 13, "URL", 1.0),  # has no class, so it does not displace the place
            (0, 3, "GPE", 0.4),
            (0, 7, "PERSON", 0.85),
        ],
        "none": [],
    }
    predictor = PresidioPredictor(FixedAnalyzer(results), ENTITIES, "de")
    assert predictor.predict([Record("a", "none"), Record("b", "Ann Lee, Oslo")]) == [
        [],
        [Span(0, 7, "NAME", 0.85), Span(9, 13, "PLACE", 0.85)],
    ]


def test_settings_with_a_mistake_are_refused() -> None:
    right = {"recognizers": ["SpacyRecognizer"], "model": "none", "entities": ENTITIES}
    for change, message in [
        ({"recognizers": []}, "at least one"),
        ({"entities": {}}, "at least one"),
        ({"entities": {"PERSON": "PERSON"}}, "PERSON, which is no class"),
        ({}, "none is not the folder of a spaCy model"),  # and it is not downloaded
    ]:
        with pytest.raises(InvalidSettings, match=message):
            load(None, right | change, ["NAME", "PLACE"])
