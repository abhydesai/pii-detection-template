"""A dataset's labels become the use case's classes, and none is lost by mistake."""

import pytest

from token_classification.label_map import apply_label_map
from token_classification.records import InvalidRecord, Record, Span

LABEL_MAP = {"NAME": "PERSON", "PET": "drop"}


def test_labels_are_mapped_and_dropped_and_an_unlabelled_record_stays_so() -> None:
    records = [
        Record("both", "Ann fed Rex", spans=(Span(0, 3, "NAME"), Span(8, 11, "PET"))),
        Record("dropped", "Rex", spans=(Span(0, 3, "PET"),)),
        Record("unlabelled", "Rex"),
    ]
    mapped = apply_label_map(records, LABEL_MAP)
    assert [r.spans for r in mapped] == [(Span(0, 3, "PERSON"),), (), None]


def test_a_label_with_no_entry_in_the_map_is_refused() -> None:
    record = Record("doc-7", "Oslo", spans=(Span(0, 4, "CITY"),))
    with pytest.raises(InvalidRecord, match="'doc-7'.*'CITY'"):
        apply_label_map([record], LABEL_MAP)
