"""Scores TAB with the benchmark's own measures, beside the two general scorers."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from token_classification.record_files import InvalidFile
from token_classification.records import Record, Span
from token_classification.scoring import character_level, exact_match
from token_classification.scoring.intervals import find_intervals
from token_classification.scoring.metrics import Counts, Metrics, RatioName
from token_classification.use_case import UseCase

# Each is a ratio of its own: the last word of its name says which one its counts give.
MEASURES = (
    "token_recall",
    "mention_recall",
    "direct_entity_recall",
    "quasi_entity_recall",
    "token_precision",
)

# What may stay readable in an annotation that is masked: these characters, and words
# that say little. The benchmark finds the words by part of speech with a language model.
# This list has the ones that model finds most often in the annotations, so no model is
# needed. It goes by spelling alone, so single words can differ from the benchmark's, and
# it does not try to cover every one. A capital A or V is mostly an initial, so it is
# left out.
_FREE_CHARACTERS = frozenset(" ,.-;:/&()[]–'\" ’“”")
_FREE_WORDS = re.compile(
    r"\b(?:a|v|(?i:mr|mrs|ms|no|nr|about|of|and|or|but|nor|the|an|this|these|any|every"
    r"|each|some|to|in|for|between|on|by|with|as|from|at|than|per|over|until|under|through"
    r"|into|during|against|before|within|towards|like|out|up|not))\b|(?<=['’])s\b"
)


@dataclass(frozen=True)
class TabMetrics:
    """The counts of the benchmark's measures, and what the general scorers give."""

    measures: Mapping[str, Counts]
    intervals: Mapping[RatioName, tuple[float, float] | None]
    general: Mapping[str, Metrics]

    def to_json(self) -> dict[str, Any]:
        """Return what `metrics.json` holds."""
        values = {name: _ratio(name, counts) for name, counts in self.measures.items()}
        f1 = _f1(values["token_precision"], values["token_recall"])
        intervals = {
            name: self.intervals["classes", name, _kind(name)] for name in self.measures
        }
        return {
            "benchmark": {**values, "token_f1": f1, "intervals": intervals},
            **{name: metrics.to_json() for name, metrics in self.general.items()},
        }


def score(
    records: Sequence[Record],
    predictions: Mapping[str, Sequence[Span]],
    use_case: UseCase,
    records_folder: Path,
) -> TabMetrics:
    """Score the predictions against the annotations the reader kept.

    A record is one annotator's, so the sums over the records are the benchmark's totals
    over the annotators. An interval comes from resampling whole documents.
    """
    annotations = _read_annotations(records_folder / "annotations.jsonl")
    documents: dict[tuple[str, str], dict[str, Counts]] = {}
    for record in records:
        if record.id not in annotations:
            raise InvalidFile(f"annotations.jsonl has no line for the record {record.id}")
        totals = documents.setdefault(record.group_key, dict.fromkeys(MEASURES, Counts()))
        found = count(record.text, annotations[record.id], predictions[record.id])
        for name, counts in found.items():
            totals[name] += counts
    units = list(documents.values())
    given = (records, predictions, use_case, records_folder)
    return TabMetrics(
        {name: sum((unit[name] for unit in units), Counts()) for name in MEASURES},
        find_intervals(units, MEASURES, use_case.evaluation.resamples),
        {
            "exact_match": exact_match.score(*given),
            "character_level": character_level.score(*given),
        },
    )


def count(
    text: str, mentions: Sequence[Mapping[str, Any]], predicted: Sequence[Span]
) -> dict[str, Counts]:
    """Return the counts of one record for each of the benchmark's measures.

    An entity is masked when each of its mentions to mask is. Once one mention of an
    entity is to be masked, the benchmark counts all of them in the recall of tokens and
    of mentions. An entity is direct when its first mention is.
    """
    hidden = {i for span in predicted for i in range(span.start, span.end)}
    hidden.update(i for i, character in enumerate(text) if character in _FREE_CHARACTERS)
    hidden.update(i for word in _FREE_WORDS.finditer(text) for i in range(*word.span()))

    def is_hidden(bounds: tuple[int, int]) -> bool:
        return hidden.issuperset(range(*bounds))

    entities: dict[str, list[Mapping[str, Any]]] = {}
    for mention in mentions:
        entities.setdefault(mention["entity"], []).append(mention)
    recalled: dict[str, list[bool]] = {name: [] for name in MEASURES}
    masks: list[tuple[int, int]] = []
    for of_entity in entities.values():
        to_mask = [_bounds(m) for m in of_entity if m["identifier_type"] != "NO_MASK"]
        if not to_mask:
            continue
        masks.extend(to_mask)
        direct = of_entity[0]["identifier_type"] == "DIRECT"
        kind = "direct_entity_recall" if direct else "quasi_entity_recall"
        recalled[kind].append(all(map(is_hidden, to_mask)))
        for bounds in map(_bounds, of_entity):
            recalled["mention_recall"].append(is_hidden(bounds))
            recalled["token_recall"].extend(map(is_hidden, _tokens(text, bounds)))
    right = [
        any(start <= token[0] and token[1] <= end for start, end in masks)
        for span in predicted
        for token in _tokens(text, (span.start, span.end))
    ]
    counts = {
        name: Counts(true_positives=sum(hits), false_negatives=len(hits) - sum(hits))
        for name, hits in recalled.items()
    }
    counts["token_precision"] = Counts(sum(right), len(right) - sum(right))
    return counts


def _read_annotations(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Return each record's mentions. The reader wrote the file, so only its absence is
    checked: a trial and a prepare run have it, and a file of records elsewhere may not.
    """
    if not path.is_file():
        raise InvalidFile(
            f"{path} is not there; score the records where Prepare put them"
        )
    with path.open(encoding="utf-8") as lines:
        return {line["id"]: line["mentions"] for line in map(json.loads, lines)}


def _bounds(mention: Mapping[str, Any]) -> tuple[int, int]:
    return mention["start"], mention["end"]


def _tokens(text: str, bounds: tuple[int, int]) -> list[tuple[int, int]]:
    """Return the runs of letters and digits inside the bounds."""
    start, end = bounds
    return [
        (start + word.start(), start + word.end())
        for word in re.finditer(r"\w+", text[start:end])
    ]


def _kind(measure: str) -> str:
    return measure.rsplit("_", 1)[-1]


def _ratio(measure: str, counts: Counts) -> float | None:
    return counts.ratios()[_kind(measure)]


def _f1(precision: float | None, recall: float | None) -> float | None:
    """Return the harmonic mean, which is 0 when one of the two has nothing under it."""
    if precision is None and recall is None:
        return None
    if not precision or not recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)
