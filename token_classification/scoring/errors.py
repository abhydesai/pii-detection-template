"""Lists the spans a predictor missed or got wrong, for a person to read."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from token_classification.records import Record, Span


def list_errors(
    records: Sequence[Record],
    predictions: Mapping[str, Sequence[Span]],
    characters_around: int,
) -> Iterator[dict[str, Any]]:
    """Yield each missed and each wrong span under exact match, in the texts' order.

    With no characters around it, the span's own text is left out too, for data that
    must not be copied.
    """
    for record in records:
        labelled = {(s.start, s.end, s.label) for s in record.spans or ()}
        predicted = {(s.start, s.end, s.label) for s in predictions[record.id]}
        for start, end, label in sorted(labelled ^ predicted):
            missed = (start, end, label) in labelled
            line: dict[str, Any] = {
                "id": record.id,
                "error": "missed" if missed else "wrong",
                "start": start,
                "end": end,
                "label": label,
            }
            if characters_around:
                line["before"] = record.text[max(0, start - characters_around) : start]
                line["text"] = record.text[start:end]
                line["after"] = record.text[end : end + characters_around]
            yield line
