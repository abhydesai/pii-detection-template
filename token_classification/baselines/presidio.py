"""Runs Microsoft Presidio's analyzer and returns what it finds as spans."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from token_classification.join_predictors import join
from token_classification.records import Record, Span
from token_classification.use_case import REPO_ROOT, InvalidSettings, build_settings


@dataclass(frozen=True)
class PresidioSettings:
    """What `predictor.settings` holds in a use case that uses Presidio."""

    recognizers: tuple[str, ...]  # Presidio's class names, as in EmailRecognizer
    model: str  # the folder of a spaCy model, from the repo's root
    entities: dict[str, str]  # Presidio's entity type to the class of its spans
    language: str = "en"


class Analyzer(Protocol):
    """The part of Presidio's `AnalyzerEngine` that is used here."""

    def analyze(self, text: str, language: str, entities: list[str]) -> Sequence[Any]:
        """Return results with a start, an end, an entity type and a score."""


class PresidioPredictor:
    """Returns the analyzer's results, one of each two that overlap."""

    def __init__(
        self, analyzer: Analyzer, entities: Mapping[str, str], language: str
    ) -> None:
        self._analyzer = analyzer
        self._entities = entities
        self._language = language

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the spans of each record, in the records' order."""
        return [join((0, span) for span in self._find(r.text)) for r in records]

    def _find(self, text: str) -> list[Span]:
        """Return the spans of the entity types that have a class. They can overlap."""
        found = self._analyzer.analyze(text, self._language, list(self._entities))
        return [
            Span(r.start, r.end, self._entities[r.entity_type], float(r.score))
            for r in found
        ]


def load(
    folder: Path | None, settings: Mapping[str, Any], classes: Sequence[str]
) -> PresidioPredictor:
    """Return the predictor of the settings. It has no fit, so `folder` is unused.

    This refuses the usual mistakes in the settings. It does not look into the language
    model's files, which spaCy checks as it loads them.
    """
    given = build_settings(PresidioSettings, dict(settings), "predictor.settings")
    if not given.recognizers or not given.entities:
        raise InvalidSettings("recognizers and entities must hold at least one each")
    for entity, label in given.entities.items():
        if label not in classes:
            raise InvalidSettings(f"entities gives {entity} {label}, which is no class")
    # Presidio would download a model that is not there.
    if not (REPO_ROOT / given.model / "config.cfg").is_file():
        raise InvalidSettings(f"model: {given.model} is not the folder of a spaCy model")
    return PresidioPredictor(_build_analyzer(given), given.entities, given.language)


def _build_analyzer(settings: PresidioSettings) -> Analyzer:
    """Return Presidio's analyzer with the settings' recognizers and no others.

    Those that download a model of their own or call a service are refused.
    """
    import tldextract  # ty: ignore[import-not-found]
    from presidio_analyzer import (  # ty: ignore[import-not-found]
        AnalyzerEngine,
        PatternRecognizer,
        RecognizerRegistry,
        predefined_recognizers,
    )
    from presidio_analyzer.nlp_engine import (  # ty: ignore[import-not-found]
        SpacyNlpEngine,
    )

    # The recognizer of e-mail addresses checks their domain with this list of domains.
    # It would download the list; this takes the one in the package.
    tldextract.tldextract.TLD_EXTRACTOR = tldextract.TLDExtract(
        cache_dir=None, suffix_list_urls=()
    )
    recognizers = []
    for name in settings.recognizers:
        kind: Any = getattr(predefined_recognizers, name, None)
        by_form = isinstance(kind, type) and issubclass(kind, PatternRecognizer)
        if not by_form and name not in ("SpacyRecognizer", "PhoneRecognizer"):
            problem = "is not one of Presidio's that this predictor can run"
            raise InvalidSettings(f"recognizers: {name} {problem}")
        recognizers.append(kind(supported_language=settings.language))
    known = {entity for one in recognizers for entity in one.supported_entities}
    if unknown := [entity for entity in settings.entities if entity not in known]:
        raise InvalidSettings(f"entities: none of the recognizers finds {unknown[0]}")
    model = {
        "lang_code": settings.language,
        "model_name": str(REPO_ROOT / settings.model),
    }
    return AnalyzerEngine(
        registry=RecognizerRegistry(recognizers, supported_languages=[settings.language]),
        nlp_engine=SpacyNlpEngine(models=[model]),
        supported_languages=[settings.language],
    )
