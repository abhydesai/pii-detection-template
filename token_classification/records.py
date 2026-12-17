"""The record and the span every part of the pipeline shares, and their rules."""

from collections.abc import Collection, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """A stretch of a text with a class. Offsets count characters (code points)."""

    start: int
    end: int  # one past the last character
    label: str
    score: float | None = None  # predictions only; each predictor says what it means


@dataclass(frozen=True)
class Record:
    """A text to tag, with its spans when it is labelled."""

    id: str
    text: str
    question: str | None = None
    spans: tuple[Span, ...] | None = None  # None: unlabelled. (): labelled, no spans
    group: str | None = None  # None: the record is its own group

    @property
    def group_key(self) -> tuple[str, str]:
        """Return what its group is told apart by, so an id never equals a group."""
        return ("id", self.id) if self.group is None else ("group", self.group)


class InvalidRecord(ValueError):
    """A record that breaks a rule of the contract, with its id and the rule."""

    def __init__(self, record_id: str, problem: str) -> None:
        super().__init__(f"record {record_id!r}: {problem}")
        self.record_id = record_id


class InvalidPredictions(ValueError):
    """Predictions that do not go with the records they were made for."""


def check_record(record: Record, classes: Collection[str], has_question: bool) -> None:
    """Raise `InvalidRecord` when the record breaks a rule of the contract."""
    if has_question and not (record.question or "").strip():
        raise InvalidRecord(record.id, "the use case has a question and it has none")
    if not has_question and record.question is not None:
        raise InvalidRecord(record.id, "the use case has no question and it has one")
    if any(span.score is not None for span in record.spans or ()):
        raise InvalidRecord(record.id, "a span of a record has a score")
    check_spans(record.id, record.text, record.spans or (), classes)


def check_labelled(records: Iterable[Record]) -> None:
    """Raise `InvalidRecord` for an unlabelled record, where the labels are needed."""
    for record in records:
        if record.spans is None:
            raise InvalidRecord(record.id, "it is unlabelled, and its labels are needed")


def check_spans(
    record_id: str, text: str, spans: Iterable[Span], classes: Collection[str]
) -> None:
    """Raise `InvalidRecord` for a span outside the text, of no class, or overlapping."""
    previous: Span | None = None
    for span in sorted(spans, key=lambda span: (span.start, span.end)):
        where = f"the span {span.start} to {span.end}"
        if span.start >= span.end:
            raise InvalidRecord(record_id, f"{where} is empty")
        if span.start < 0 or span.end > len(text):
            problem = f"{where} is outside the text of {len(text)} characters"
            raise InvalidRecord(record_id, problem)
        if span.label not in classes:
            problem = f"{where} has the label {span.label!r}, which is not a class"
            raise InvalidRecord(record_id, problem)
        if previous is not None and span.start < previous.end:
            problem = f"{where} overlaps the span {previous.start} to {previous.end}"
            raise InvalidRecord(record_id, problem)
        previous = span


def check_records(
    records: Iterable[Record], classes: Collection[str], has_question: bool
) -> None:
    """Check every record, and that no two records share an id."""
    seen: set[str] = set()
    for record in records:
        if record.id in seen:
            raise InvalidRecord(record.id, "its id is used by an earlier record")
        seen.add(record.id)
        check_record(record, classes, has_question)
