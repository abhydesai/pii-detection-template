"""The rules of the contract refuse the record that breaks them."""

import pytest

from token_classification.records import (
    InvalidRecord,
    Record,
    Span,
    check_record,
    check_records,
)

CLASSES = ("PERSON", "PLACE")
TEXT = "Ann lives in Oslo."
ANN = Span(0, 3, "PERSON")


def test_a_labelled_an_empty_and_an_unlabelled_record_are_accepted() -> None:
    records = [
        Record("touching", TEXT, spans=(Span(3, 9, "PLACE"), ANN)),
        Record("to-the-end", TEXT, spans=(Span(13, len(TEXT), "PLACE"),)),
        Record("no-spans", TEXT, spans=()),
        Record("unlabelled", TEXT),
    ]
    check_records(records, CLASSES, has_question=False)


@pytest.mark.parametrize(
    ("spans", "problem"),
    [
        ((Span(-1, 3, "PERSON"),), "outside the text"),
        ((Span(13, len(TEXT) + 1, "PLACE"),), "outside the text"),
        ((Span(3, 3, "PERSON"),), "empty"),
        ((Span(3, 0, "PERSON"),), "empty"),
        ((Span(0, 3, "ANIMAL"),), "not a class"),
        ((ANN, Span(2, 9, "PLACE")), "overlaps"),
        ((Span(2, 9, "PLACE"), ANN), "overlaps"),
        ((ANN, ANN), "overlaps"),
        ((Span(0, 3, "PERSON", 0.9),), "has a score"),
    ],
)
def test_a_span_that_breaks_a_rule_is_refused_with_the_records_id(
    spans: tuple[Span, ...], problem: str
) -> None:
    with pytest.raises(InvalidRecord, match=problem) as refused:
        check_record(Record("doc-7", TEXT, spans=spans), CLASSES, has_question=False)
    assert refused.value.record_id == "doc-7"
    assert "doc-7" in str(refused.value)


@pytest.mark.parametrize("question", [None, "", "  \n"])
def test_a_record_without_a_question_is_refused_where_the_use_case_has_one(
    question: str | None,
) -> None:
    with pytest.raises(InvalidRecord, match="doc-7"):
        check_record(Record("doc-7", TEXT, question), CLASSES, has_question=True)


@pytest.mark.parametrize("question", ["Who lives in Oslo?", ""])
def test_a_record_with_a_question_is_refused_where_the_use_case_has_none(
    question: str,
) -> None:
    with pytest.raises(InvalidRecord, match="doc-7"):
        check_record(Record("doc-7", TEXT, question), CLASSES, has_question=False)


def test_two_records_with_one_id_are_refused() -> None:
    records = [Record("a", TEXT), Record("b", TEXT), Record("a", "Another text.")]
    with pytest.raises(InvalidRecord, match="'a'"):
        check_records(records, CLASSES, has_question=False)
