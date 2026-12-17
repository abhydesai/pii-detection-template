"""Turns a dataset's own labels into the use case's classes."""

from collections.abc import Iterable, Mapping
from dataclasses import replace

from token_classification.records import InvalidRecord, Record, Span
from token_classification.use_case import DROP


def apply_label_map(
    records: Iterable[Record], label_map: Mapping[str, str]
) -> list[Record]:
    """Return the records with each span's label mapped, or the span dropped.

    A label with no entry is refused, so a class of the dataset is not lost by mistake.
    """
    return [
        record
        if record.spans is None
        else replace(record, spans=_map_spans(record.id, record.spans, label_map))
        for record in records
    ]


def _map_spans(
    record_id: str, spans: Iterable[Span], label_map: Mapping[str, str]
) -> tuple[Span, ...]:
    mapped = []
    for span in spans:
        if span.label not in label_map:
            problem = f"the dataset's label {span.label!r} has no entry in the label map"
            raise InvalidRecord(record_id, problem)
        if label_map[span.label] != DROP:
            mapped.append(replace(span, label=label_map[span.label]))
    return tuple(mapped)
