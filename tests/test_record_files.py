"""Records and predictions come back from their files as they were written."""

import json
from pathlib import Path

import pytest

from token_classification.record_files import (
    InvalidFile,
    read_predictions,
    read_records,
    write_predictions,
    write_records,
)
from token_classification.records import InvalidRecord, Record, Span, check_records


def marked(record_id: str, marked_text: str) -> Record:
    """Make a record whose one span is the part between the two bars."""
    before, inside, after = marked_text.split("|")
    span = Span(len(before), len(before) + len(inside), "NAME")
    return Record(record_id, before + inside + after, spans=(span,))


AWKWARD = {
    "combining marks": ("Signed by |Renée Zoë| today", "Renée Zoë"),
    "joined emoji": ("\U0001f468‍\U0001f469‍\U0001f467 of |Ann|!", "Ann"),
    "outside the basic plane": ("\U0001d49c\U00020000 and |\U00020001x|", "\U00020001x"),
    "CRLF line ends": ("One\r\n|Ann\r\nLee|\r\n", "Ann\r\nLee"),
    "a lone carriage return": ("One\r|Ann|\r", "Ann"),
    "line separators": ("One \x85|Ann|\x0c", "Ann"),
    "a no-break space": ("Dr |Ann Lee|", "Ann Lee"),
    "right-to-left text": ("שלום |דנה כהן| מאוסלו", "דנה כהן"),
    "a byte order mark": ("﻿|Ann| left", "Ann"),
}


@pytest.mark.parametrize("kind", AWKWARD)
def test_offsets_hold_on_awkward_text_through_a_write_and_a_read(
    kind: str, tmp_path: Path
) -> None:
    marked_text, name = AWKWARD[kind]
    record = marked(kind, marked_text)
    write_records(tmp_path / "records.jsonl", [record, Record("next", "More.")])

    read, following = read_records(tmp_path / "records.jsonl")

    assert read == record
    assert following.id == "next"
    check_records([read], ["NAME"], has_question=False)
    assert read.spans is not None
    assert read.text[read.spans[0].start : read.spans[0].end] == name


def test_every_field_and_the_lack_of_one_survive_a_write_and_a_read(
    tmp_path: Path,
) -> None:
    records = [
        Record("unlabelled", "Ann."),
        Record("no spans", "Ann.", spans=()),
        Record("full", "Ann.", "Who?", (Span(0, 3, "NAME"),), "group-1"),
    ]
    write_records(tmp_path / "records.jsonl", records)

    assert read_records(tmp_path / "records.jsonl") == records
    unlabelled, *_ = (tmp_path / "records.jsonl").read_text("utf-8").splitlines()
    assert json.loads(unlabelled) == {"id": "unlabelled", "text": "Ann."}


def test_predictions_keep_their_scores_order_and_repeated_ids(tmp_path: Path) -> None:
    predictions = [
        ("b", (Span(0, 3, "NAME", 0.98), Span(4, 6, "NAME"))),
        ("a", ()),
        ("b", ()),
    ]
    write_predictions(tmp_path / "predictions.jsonl", predictions)

    assert read_predictions(tmp_path / "predictions.jsonl") == predictions


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ('{"id": "a", "text": "Ann."', "line 2"),
        ("", "line 2"),
        ('["a", "Ann."]', "JSON object"),
        ('{"id": "a"}', "missing text"),
        ('{"id": 7, "text": "Ann."}', "id has the wrong type"),
        ('{"id": "a", "text": "Ann.", "label": "x"}', "unknown key label"),
        ('{"id": "a", "text": "Ann.", "spans": null}', "spans has the wrong type"),
        ('{"id": "a", "text": "Ann.", "spans": [{"start": 0}]}', "missing end, label"),
        (
            '{"id": "a", "text": "Ann", "spans": '
            + '[{"start": 0.0, "end": 3, "label": "N"}]}',
            "start has the wrong type",
        ),
        (
            '{"id": "a", "text": "Ann", "spans": '
            + '[{"start": 0, "end": 3, "label": "N", "score": 0.9}]}',
            "unknown key score",
        ),
    ],
)
def test_a_line_that_is_not_a_record_is_refused_with_its_number(
    line: str, problem: str, tmp_path: Path
) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text('{"id": "first", "text": "Ann."}\n' + line + "\n", "utf-8")
    with pytest.raises(InvalidFile, match=problem) as refused:
        read_records(path)
    assert f"{path}, line 2" in str(refused.value)


def test_a_file_in_another_encoding_is_refused_with_the_line(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_bytes('{"id": "a", "text": "Ren\u00e9"}\n'.encode("cp1252"))
    with pytest.raises(InvalidFile, match="line 1"):
        read_records(path)


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ('{"id": "a"}', "missing spans"),
        ('{"id": "a", "spans": [], "text": "Ann."}', "unknown key text"),
        ('{"id": "a", "spans": {}}', "spans has the wrong type"),
        (
            '{"id": "a", "spans": '
            + '[{"start": 0, "end": 3, "label": "N", "score": NaN}]}',
            "NaN is not a number",
        ),
    ],
)
def test_a_line_that_is_not_a_prediction_is_refused_with_its_number(
    line: str, problem: str, tmp_path: Path
) -> None:
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"id": "first", "spans": []}\n' + line + "\n", "utf-8")
    with pytest.raises(InvalidFile, match=problem) as refused:
        read_predictions(path)
    assert f"{path}, line 2" in str(refused.value)


def test_a_refused_score_leaves_no_file(tmp_path: Path) -> None:
    not_a_number = (Span(0, 3, "NAME", float("nan")),)
    with pytest.raises(ValueError, match="JSON"):
        write_predictions(tmp_path / "file.jsonl", [("a", ()), ("b", not_a_number)])

    scored = Record("doc-7", "Ann.", spans=(Span(0, 3, "NAME", 0.9),))
    with pytest.raises(InvalidRecord, match="'doc-7'.*score"):
        write_records(tmp_path / "file.jsonl", [Record("a", "Ann."), scored])

    assert not (tmp_path / "file.jsonl").exists()
