"""Finds structured identifiers by their form, with the rules a use case's settings have."""

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from token_classification.join_predictors import join
from token_classification.records import Record, Span
from token_classification.rules.validators import REGIONS, VALIDATORS
from token_classification.use_case import InvalidSettings, build_settings


@dataclass(frozen=True)
class Rule:
    """A regular expression, and what its matches become."""

    name: str  # for the messages about the rule
    label: str
    pattern: str
    score: float  # of each of its spans
    validator: str | None = None  # a key of `VALIDATORS`
    region: str | None = None  # with `phone`: the country, as in GB


@dataclass(frozen=True)
class RulesSettings:
    """What `predictor.settings` holds in a use case that uses rules."""

    rules: tuple[Rule, ...]


class RulesPredictor:
    """Returns the matches of its rules that pass their validators."""

    def __init__(self, rules: Sequence[Rule]) -> None:
        self._rules = [(rule, re.compile(rule.pattern)) for rule in rules]

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the spans of each record, in the records' order."""
        return [join((0, span) for span in self._find(r.text)) for r in records]

    def _find(self, text: str) -> Iterator[Span]:
        """Return every rule's spans, which can overlap.

        A match that is empty or fails its validator is dropped, and the search goes on
        after it. This does not look for a shorter match inside one that failed.
        """
        for rule, pattern in self._rules:
            for match in pattern.finditer(text):
                if not match[0]:
                    continue
                if rule.validator is None or VALIDATORS[rule.validator](
                    match[0], rule.region
                ):
                    yield Span(match.start(), match.end(), rule.label, rule.score)


def load(
    folder: Path | None, settings: Mapping[str, Any], classes: Sequence[str]
) -> RulesPredictor:
    """Return the predictor of the settings' rules. It has no fit, so `folder` is unused.

    This refuses the usual mistakes in a rule, with its name. It does not look for a
    pattern that takes very long on some text.
    """
    rules = build_settings(RulesSettings, dict(settings), "predictor.settings").rules
    if not rules:
        raise InvalidSettings("predictor.settings.rules must hold at least one rule")
    for rule in rules:
        if problem := _find_problem(rule, classes):
            raise InvalidSettings(f"the rule {rule.name}: {problem}")
    return RulesPredictor(rules)


def _find_problem(rule: Rule, classes: Sequence[str]) -> str | None:
    """Return what is wrong with the rule, if anything is."""
    if rule.label not in classes:
        return f"its label {rule.label} is not a class"
    if not math.isfinite(rule.score):
        return "its score is not a finite number"
    if rule.validator is not None and rule.validator not in VALIDATORS:
        return f"its validator {rule.validator} is not one of {', '.join(VALIDATORS)}"
    if rule.region is not None and rule.validator != "phone":
        return "a region goes with the validator phone, and only there"
    if rule.region is not None and rule.region not in REGIONS:
        return f"its region {rule.region} is not a country's two letters, as in GB"
    try:
        re.compile(rule.pattern)
    except re.error as error:
        return f"its pattern is not a regular expression: {error}"
    return None
