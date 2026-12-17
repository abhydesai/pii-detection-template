"""Makes one predictor of several, whose spans do not overlap."""

import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from token_classification.predict import predict_spans
from token_classification.predictor import Predictor
from token_classification.records import Record, Span
from token_classification.use_case import (
    REPO_ROOT,
    InvalidSettings,
    build_settings,
    load_function,
)


@dataclass(frozen=True)
class Part:
    """One of the predictors that are joined."""

    name: str  # for the messages about the part
    priority: int  # the higher one is kept where two parts' spans overlap
    load: str  # its file from the repo's root
    settings: dict[str, Any] = field(default_factory=dict)
    fit_run: str | None = None  # from the repo's root. None: the part has no fit
    classes: tuple[str, ...] | None = None  # those it finds. None: the use case's


@dataclass(frozen=True)
class JoinSettings:
    """What `predictor.settings` holds in a use case that joins predictors."""

    parts: tuple[Part, ...]


class JoinedPredictor:
    """Returns the spans of its parts, one of each two that overlap."""

    def __init__(self, parts: Sequence[tuple[int, Predictor, Sequence[str]]]) -> None:
        self._parts = parts  # the priority, the predictor and the classes of each

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the spans of each record, in the records' order."""
        found: list[list[tuple[int, Span]]] = [[] for _ in records]
        for priority, predictor, classes in self._parts:
            predictions = predict_spans(predictor, records, classes)
            for spans, more in zip(found, predictions, strict=True):
                spans.extend((priority, span) for span in more)
        return [join(spans) for spans in found]


def load(
    folder: Path | None, settings: Mapping[str, Any], classes: Sequence[str]
) -> JoinedPredictor:
    """Return the predictor that joins the settings' parts.

    This refuses the usual mistakes in a part, with its name. It does not look into the
    folder of a part's fit, which is that predictor's own to check.
    """
    if folder is not None:
        raise InvalidSettings("a join has no fit; give each part its own fit_run")
    parts = build_settings(JoinSettings, dict(settings), "predictor.settings").parts
    names = [part.name for part in parts]
    if not names or len(set(names)) < len(names):
        raise InvalidSettings("parts must hold at least one, each with its own name")
    joined = []
    for part in parts:
        own = classes if part.classes is None else part.classes
        if unknown := [name for name in own if name not in classes]:
            problem = f"{unknown[0]} is not a class of the use case"
            raise InvalidSettings(f"the part {part.name}: {problem}")
        joined.append((part.priority, _load_part(part, own), own))
    return JoinedPredictor(joined)


def _load_part(part: Part, classes: Sequence[str]) -> Predictor:
    fitted = None if part.fit_run is None else REPO_ROOT / part.fit_run / "predictor"
    if fitted is not None and not fitted.is_dir():
        raise InvalidSettings(f"the part {part.name}: there is no folder {fitted}")
    try:
        return load_function(part.load, REPO_ROOT)(fitted, part.settings, classes)
    except InvalidSettings as error:
        raise InvalidSettings(f"the part {part.name}: {error}") from error


def join(spans: Iterable[tuple[int, Span]]) -> list[Span]:
    """Return the spans to keep where some overlap, in the text's order.

    Each span comes with its priority. Of two that overlap, the one with the higher
    priority is kept, then the higher score, the longer one and the earlier start. A span
    with no score comes after those that have one.
    """

    def rank(item: tuple[int, Span]) -> tuple[float, ...]:
        priority, span = item
        score = -math.inf if span.score is None else span.score
        return -priority, -score, span.start - span.end, span.start

    kept: list[Span] = []
    for _, span in sorted(spans, key=rank):
        # What is kept is in order and apart, so only the two neighbours can overlap.
        at = bisect_left(kept, span.start, key=lambda other: other.start)
        after_previous = at == 0 or kept[at - 1].end <= span.start
        before_next = at == len(kept) or span.end <= kept[at].start
        if after_previous and before_next:
            kept.insert(at, span)
    return kept
