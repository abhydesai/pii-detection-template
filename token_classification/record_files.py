"""Reads and writes the JSON Lines files of records and of predictions."""

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from token_classification.records import InvalidRecord, Record, Span

_RECORD_KEYS = {"id", "text", "question", "spans", "group"}
_PREDICTION_KEYS = {"id", "spans"}
_SPAN_KEYS = {"start", "end", "label"}


class InvalidFile(ValueError):
    """A line that is not a record or a prediction, with its file and line number."""


def write_records(path: Path, records: Iterable[Record]) -> None:
    """Write one record per line. A field that is `None` is left out of its line."""
    write_lines(path, (_record_to_json(record) for record in records))


def read_records(path: Path) -> list[Record]:
    """Return the records of a file, in the file's order."""
    return [_parse(path, number, line, _record) for number, line in _lines(path)]


def write_predictions(
    path: Path, predictions: Iterable[tuple[str, Sequence[Span]]]
) -> None:
    """Write one prediction per line: a record's id and its spans."""
    lines = (
        {"id": record_id, "spans": [_span_to_json(span) for span in spans]}
        for record_id, spans in predictions
    )
    write_lines(path, lines)


def read_predictions(path: Path) -> list[tuple[str, tuple[Span, ...]]]:
    """Return each line's record id and spans, with a repeated id kept for the caller."""
    return [_parse(path, number, line, _prediction) for number, line in _lines(path)]


def write_lines(path: Path, lines: Iterable[Mapping[str, Any]]) -> None:
    """Write one JSON object per line."""
    # Every line is made before the file is opened, so a refused one leaves no file.
    text = "".join(
        json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n" for line in lines
    )
    # The newline is set so that a file has the same bytes on every system.
    path.write_text(text, encoding="utf-8", newline="\n")


def _lines(path: Path) -> Iterator[tuple[int, bytes]]:
    """Yield each line with its number. Only a line feed ends a line."""
    with path.open("rb") as file:
        yield from enumerate(file, start=1)


def _parse[T](path: Path, number: int, line: bytes, read: Callable[[Any], T]) -> T:
    """Read one line, naming the file and the line when it cannot be read.

    This covers the ways a file written by hand or by another tool usually goes wrong:
    a line that is not UTF-8 or not JSON, a missing or unknown key, and a value of the
    wrong type. It does not try to cover every possible input.
    """
    try:
        return read(json.loads(line.decode("utf-8"), parse_constant=_refuse_constant))
    except (TypeError, ValueError) as error:
        raise InvalidFile(f"{path}, line {number}: {error}") from error


def _refuse_constant(name: str) -> None:
    # Python reads and writes these, but they are not JSON.
    raise ValueError(f"{name} is not a number a file can hold")


def _record(line: Any) -> Record:
    _check_keys(line, required={"id", "text"}, allowed=_RECORD_KEYS)
    return Record(
        id=_typed(line, "id", str),
        text=_typed(line, "text", str),
        question=_typed(line, "question", str) if "question" in line else None,
        spans=_spans(line, _SPAN_KEYS) if "spans" in line else None,
        group=_typed(line, "group", str) if "group" in line else None,
    )


def _prediction(line: Any) -> tuple[str, tuple[Span, ...]]:
    _check_keys(line, required=_PREDICTION_KEYS, allowed=_PREDICTION_KEYS)
    return _typed(line, "id", str), _spans(line, _SPAN_KEYS | {"score"})


def _spans(line: dict[str, Any], allowed: set[str]) -> tuple[Span, ...]:
    return tuple(_span(span, allowed) for span in _typed(line, "spans", list))


def _span(span: Any, allowed: set[str]) -> Span:
    _check_keys(span, required=_SPAN_KEYS, allowed=allowed)
    return Span(
        start=_typed(span, "start", int),
        end=_typed(span, "end", int),
        label=_typed(span, "label", str),
        score=float(_typed(span, "score", (int, float))) if "score" in span else None,
    )


def _check_keys(value: Any, required: set[str], allowed: set[str]) -> None:
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    if missing := required - value.keys():
        raise ValueError(f"missing {', '.join(sorted(missing))}")
    if unknown := value.keys() - allowed:
        raise ValueError(f"unknown key {', '.join(sorted(unknown))}")


def _typed(line: dict[str, Any], key: str, kind: type | tuple[type, ...]) -> Any:
    value = line[key]
    # `True` is an `int` to Python, and no field here is a true or false.
    if isinstance(value, bool) or not isinstance(value, kind):
        raise TypeError(f"{key} has the wrong type: {value!r}")
    return value


def _record_to_json(record: Record) -> dict[str, Any]:
    line: dict[str, Any] = {"id": record.id, "text": record.text}
    if record.question is not None:
        line["question"] = record.question
    if record.group is not None:
        line["group"] = record.group
    if record.spans is not None:
        if any(span.score is not None for span in record.spans):
            raise InvalidRecord(record.id, "a span of a record has a score")
        line["spans"] = [_span_to_json(span) for span in record.spans]
    return line


def _span_to_json(span: Span) -> dict[str, Any]:
    line: dict[str, Any] = {"start": span.start, "end": span.end, "label": span.label}
    if span.score is not None:
        line["score"] = span.score
    return line
