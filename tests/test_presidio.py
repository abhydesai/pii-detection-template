"""Presidio's results become spans of the use case's classes.

Presidio is not installed for the tests. A stand-in gives results of the same shape.
"""

import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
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


class PatternRecognizer:
    """Stands in for Presidio's recognizers of a form."""

    supported_entities = ("EMAIL_ADDRESS",)

    def __init__(self, supported_language: str) -> None:
        self.language = supported_language


class SpacyRecognizer:
    """Stands in for the recognizer of what the language model finds."""

    supported_entities = ("PERSON",)

    def __init__(self, supported_language: str) -> None:
        self.language = supported_language


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Put modules with the names that are imported in the place of the packages."""
    presidio = ModuleType("presidio_analyzer")
    engine = ModuleType("presidio_analyzer.nlp_engine")
    domains = ModuleType("tldextract")
    recognizers = SimpleNamespace(
        EmailRecognizer=type("EmailRecognizer", (PatternRecognizer,), {}),
        SpacyRecognizer=SpacyRecognizer,
        MedicalNERRecognizer=type("MedicalNERRecognizer", (), {}),  # downloads a model
    )
    vars(presidio).update(
        AnalyzerEngine=SimpleNamespace,
        PatternRecognizer=PatternRecognizer,
        RecognizerRegistry=lambda recognizers, supported_languages: recognizers,
        predefined_recognizers=recognizers,
    )
    vars(engine).update(SpacyNlpEngine=lambda models: models)
    vars(domains).update(tldextract=SimpleNamespace(), TLDExtract=SimpleNamespace)
    for module in (presidio, engine, domains):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return domains


def test_the_analyzer_gets_the_settings_recognizers_language_and_model(
    stand_ins: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: dict[str, Any] = {}

    def build_analyzer(**inputs: Any) -> FixedAnalyzer:
        given.update(inputs)
        return FixedAnalyzer({"Ann": [(0, 3, "PERSON", 0.9)]})

    monkeypatch.setattr("presidio_analyzer.AnalyzerEngine", build_analyzer)
    (tmp_path / "config.cfg").touch()
    settings = {
        "recognizers": ["SpacyRecognizer", "EmailRecognizer"],
        "model": str(tmp_path),
        "language": "de",
        "entities": {"PERSON": "NAME", "EMAIL_ADDRESS": "EMAIL"},
    }
    predictor = load(None, settings, ["NAME", "EMAIL"])
    assert predictor.predict([Record("a", "Ann")]) == [[Span(0, 3, "NAME", 0.9)]]
    names = [(type(one).__name__, one.language) for one in given["registry"]]
    assert names == [("SpacyRecognizer", "de"), ("EmailRecognizer", "de")]
    assert given["nlp_engine"] == [{"lang_code": "de", "model_name": str(tmp_path)}]
    # The list of internet domains has no address to be downloaded from.
    assert stand_ins.tldextract.TLD_EXTRACTOR.suffix_list_urls == ()

    for change, message in [
        ({"recognizers": ["Emails"]}, "Emails is not one of"),
        ({"recognizers": ["MedicalNERRecognizer"]}, "MedicalNERRecognizer is not one of"),
        ({"entities": {"PERSN": "NAME"}}, "none of the recognizers finds PERSN"),
    ]:
        with pytest.raises(InvalidSettings, match=message):
            load(None, settings | change, ["NAME", "EMAIL"])
