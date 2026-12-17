"""CoNLL-2003: the reader on invented sentences, and the comparison with seqeval."""

import json
import random
from pathlib import Path
from typing import Any

import pytest

from token_classification.record_files import (
    InvalidFile,
    write_predictions,
    write_records,
)
from token_classification.records import Record, Span
from token_classification.scoring.metrics import Counts
from token_classification.use_case import REPO_ROOT, load_function, load_use_case

USE_CASE = REPO_ROOT / "use_cases" / "conll2003"
read_conll2003 = load_function("reader.py:read_conll2003", USE_CASE)
compare = load_function("compare_with_seqeval.py:compare", USE_CASE)
run_comparison: Any = load_function("compare_with_seqeval.py:main", USE_CASE)

# Two documents. "Ann Lee" and "Bo" are two people with nothing between them.
SENTENCES = """-DOCSTART- -X- -X- O

Ann NNP B-NP {first}
Lee NNP I-NP I-PER
Bo NNP I-NP B-PER
left VBD B-VP O
Oslo NNP B-NP {first_place}
Bank NNP I-NP {after_place}
. . O O

Rain NN B-NP O

-DOCSTART- -X- -X- O

Rome NNP B-NP {first_place}
"""
B_AT_EVERY_START = {"first": "B-PER", "first_place": "B-LOC", "after_place": "B-ORG"}
B_ONLY_WHERE_NEEDED = {"first": "I-PER", "first_place": "I-LOC", "after_place": "I-ORG"}


def write_dataset(folder: Path, text: str) -> Path:
    for name in ("train.txt", "valid.txt", "test.txt"):
        (folder / name).write_text(text, "utf-8")
    return folder


def test_the_settings_can_be_loaded() -> None:
    assert load_use_case(USE_CASE).classes == ("PER", "ORG", "LOC", "MISC")


@pytest.mark.parametrize("scheme", [B_AT_EVERY_START, B_ONLY_WHERE_NEEDED])
def test_both_tag_schemes_give_the_same_records(
    scheme: dict[str, str], tmp_path: Path
) -> None:
    dataset = write_dataset(tmp_path, SENTENCES.format(**scheme))

    parts = read_conll2003(dataset, tmp_path)

    assert list(parts) == ["train", "development", "test"]
    people = (Span(0, 7, "PER"), Span(8, 10, "PER"))
    places = (Span(16, 20, "LOC"), Span(21, 25, "ORG"))
    text = "Ann Lee Bo left Oslo Bank ."
    assert parts["test"] == [
        Record("test-1", text, spans=people + places, group="test-1"),
        Record("test-2", "Rain", spans=(), group="test-1"),
        Record("test-3", "Rome", spans=(Span(0, 4, "LOC"),), group="test-2"),
    ]


def test_the_words_file_gives_back_the_words_of_every_record(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path, SENTENCES.format(**B_AT_EVERY_START))

    parts = read_conll2003(dataset, tmp_path)

    texts = {record.id: record.text for part in parts.values() for record in part}
    lines = (tmp_path / "words.jsonl").read_text("utf-8").splitlines()
    words = {line["id"]: line for line in map(json.loads, lines)}
    assert words.keys() == texts.keys()
    for record_id, line in words.items():
        found = [texts[record_id][start:end] for start, end in line["words"]]
        assert found == texts[record_id].split(" ")
    assert words["train-3"]["document"] == "train-2"


@pytest.mark.parametrize(
    "line", ["Ann", "Ann NNP B-NP S-PER", "Ann NNP B-NP B-"], ids=["no tag", "S-", "B-"]
)
def test_a_line_in_another_format_is_refused(line: str, tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path, f"-DOCSTART- -X- -X- O\n\n{line}\n")
    with pytest.raises(InvalidFile, match="line 3"):
        read_conll2003(dataset, tmp_path)


def test_each_file_is_read_into_its_own_part(tmp_path: Path) -> None:
    for name in ("train", "valid", "test"):
        text = f"-DOCSTART- -X- -X- O\n\n{name} NN B-NP O\n"
        (tmp_path / f"{name}.txt").write_text(text, "utf-8")
    parts = read_conll2003(tmp_path, tmp_path)
    texts = {part: [record.text for record in parts[part]] for part in parts}
    assert texts == {"train": ["train"], "development": ["valid"], "test": ["test"]}


def test_a_sentence_before_the_first_document_is_refused(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path, "Ann NNP B-NP B-PER\n")
    with pytest.raises(InvalidFile, match="DOCSTART"):
        read_conll2003(dataset, tmp_path)


def test_the_counts_equal_those_of_seqeval_on_random_predictions(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path, SENTENCES.format(**B_AT_EVERY_START) * 20)
    records = read_conll2003(dataset, tmp_path)["test"]
    dice = random.Random(1)
    predictions = []
    cut = 0
    for record in records:
        spans = []
        for span in record.spans:
            kind = dice.choice(("same", "class", "missed", "cut"))
            cut += kind == "cut"
            label = "MISC" if kind == "class" else span.label
            if kind != "missed":
                spans.append(Span(span.start, span.end - (kind == "cut"), label))
        predictions.append((record.id, spans))
    write_records(tmp_path / "test.jsonl", records)
    write_predictions(tmp_path / "predictions.jsonl", predictions)
    files = (tmp_path / "test.jsonl", tmp_path / "predictions.jsonl")

    ours, theirs, inside_a_word = compare(*files)

    assert inside_a_word == cut > 0
    assert theirs["PER"].true_positives > 0
    assert ours == theirs
    arguments = ["--records", str(files[0]), "--predictions", str(files[1])]
    assert run_comparison(arguments) == 0


def write_one_record(folder: Path, label: Span, predictions: list[str]) -> list[str]:
    """Write the files of one record, and return the arguments of the comparison."""
    write_records(folder / "test.jsonl", [Record("1", "Ann left", spans=(label,))])
    write_predictions(folder / "predictions.jsonl", [(i, (label,)) for i in predictions])
    (folder / "words.jsonl").write_text('{"id": "1", "words": [[0, 3], [4, 8]]}\n')
    return [
        *("--records", str(folder / "test.jsonl")),
        *("--predictions", str(folder / "predictions.jsonl")),
    ]


def test_the_comparison_fails_when_a_class_has_other_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    arguments = write_one_record(tmp_path, Span(0, 3, "PER"), ["1"])
    assert run_comparison(arguments) == 0
    wrong = {"LOC": Counts(true_positives=1)}
    monkeypatch.setitem(run_comparison.__globals__, "count", lambda *_: wrong)
    assert run_comparison(arguments) == 1
    assert "the counts differ" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("label", "predictions", "problem"),
    [
        (Span(0, 2, "PER"), ["1"], "not on whole words"),
        (Span(0, 3, "PER"), ["1", "2"], "not those of these records"),
        (Span(0, 3, "PER"), [], "not those of these records"),
    ],
    ids=["a label inside a word", "another record", "a missing record"],
)
def test_the_comparison_refuses_files_it_cannot_compare(
    label: Span, predictions: list[str], problem: str, tmp_path: Path
) -> None:
    arguments = write_one_record(tmp_path, label, predictions)
    with pytest.raises(ValueError, match=problem):
        run_comparison(arguments)
