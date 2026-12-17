"""Finds structured identifiers by their form, with the rules of a use case."""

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
        """Return every rule's spans, which can overlap."""
        for rule, pattern in self._rules:
            for start, end in _find_valid(rule, pattern, text):
                yield Span(start, end, rule.label, rule.score)


def _find_valid(
    rule: Rule, pattern: re.Pattern[str], text: str
) -> Iterator[tuple[int, int]]:
    """Return the start and the end of each match that passes the rule's validator.

    A pattern can take in digits that follow a number, such as a card's expiry date. When
    the match fails, its shorter ends are tried, the longest first, and then the search
    goes on from the next word. This covers ends and starts between words, and does not
    look for a number inside a longer run of letters and digits. A shorter end counts as
    the text's end for the pattern, so a `$` or a lookahead can match there.
    """
    validate = VALIDATORS[rule.validator] if rule.validator else None
    at = 0
    while at < len(text) and (match := pattern.search(text, at)):
        start = match.start()
        for found in _shorten(match):
            if found[0] and (validate is None or validate(found[0], rule.region)):
                yield found.span()
                at = found.end()
                break
        else:
            at = start + 1
            while match[0] and text[at - 1 : at + 1].isalnum() and at < len(text):
                at += 1


def _shorten(match: re.Match[str]) -> Iterator[re.Match[str]]:
    """Return the match, then the pattern's matches that end at an earlier word's end."""
    yield match
    text = match.string
    for end in range(match.end() - 1, match.start(), -1):
        between_words = text[end - 1].isalnum() and not text[end].isalnum()
        if between_words and (shorter := match.re.match(text, match.start(), end)):
            yield shorter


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
    except (re.error, OverflowError) as error:
        return f"its pattern is not a regular expression: {error}"
    return None
