"""The part of Presidio that is used here. The package is not installed for the checks."""

from collections.abc import Sequence
from typing import Any

from presidio_analyzer import predefined_recognizers as predefined_recognizers
from presidio_analyzer.nlp_engine import SpacyNlpEngine

class PatternRecognizer: ...

class RecognizerRegistry:
    def __init__(
        self, recognizers: list[Any], *, supported_languages: list[str]
    ) -> None: ...

class AnalyzerEngine:
    def __init__(
        self,
        *,
        registry: RecognizerRegistry,
        nlp_engine: SpacyNlpEngine,
        supported_languages: list[str],
    ) -> None: ...
    def analyze(self, text: str, language: str, entities: list[str]) -> Sequence[Any]: ...
