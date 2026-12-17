"""Prepare turns the toy datasets into files of records, or writes none of them."""

import json
from pathlib import Path

import pytest

from token_classification.__main__ import main
from token_classification.prepare import prepare
from token_classification.record_files import read_records
from token_classification.records import InvalidRecord, Record, Span
from token_classification.use_case import InvalidSettings


def change_settings(toy: Path, old: str, new: str) -> None:
    """Replace a part of the copied settings, which must be there."""
    settings = (toy / "settings.yaml").read_text("utf-8")
    assert old in settings
    (toy / "settings.yaml").write_text(settings.replace(old, new), "utf-8")


def test_the_parts_are_written_with_the_use_cases_classes(toy: Path) -> None:
    run_folder = prepare(toy)

    assert run_folder.parent == toy / "runs" / "prepare"
    settings = (toy / "settings.yaml").read_bytes()
    assert (run_folder / "settings.yaml").read_bytes() == settings
    run = json.loads((run_folder / "run.json").read_text("utf-8"))
    assert (run["command"], run["seed"]) == ("prepare", None)
    sizes = {p: len(read_records(run_folder / f"{p}.jsonl")) for p in ("train", "test")}
    assert sizes == {"train": 4, "test": 3}
    first, *_ = read_records(run_folder / "test.jsonl")
    spans = (Span(3, 7, "PLACE"), Span(9, 12, "PERSON"))
    assert first == Record("test-1", "In Rome, Ann fed Rex.", spans=spans)


def test_a_split_by_group_spreads_all_the_records_over_the_parts(toy: Path) -> None:
    shares = "{train: 0.5, development: 0.25, test: 0.25}"
    change_settings(toy, "split: official", f"split: by_group\n    shares: {shares}")

    run_folder = prepare(toy)

    parts = [read_records(run_folder / f"{p}.jsonl") for p in ("train", "test")]
    parts.append(read_records(run_folder / "development.jsonl"))
    ids = [record.id for records in parts for record in records]
    assert len(ids) == len(set(ids)) == 9
    assert {record.id.split("-")[0] for record in parts[0]} != {"train"}


def test_a_second_dataset_adds_to_the_parts_and_may_not_repeat_an_id(toy: Path) -> None:
    second = (
        "  - {name: more, reader: 'more.py:read', licence: Invented, split: official,"
        " label_map: {}}\n\npredictor:"
    )
    change_settings(toy, "\npredictor:", second)
    (toy / "data" / "more").mkdir()
    reader = (
        "from token_classification.records import Record\n"
        "def read(folder, run_folder):\n"
        "    (run_folder / 'kept.txt').write_text('for the scorer')\n"
        "    return {'train': [Record('ID', 'It snowed.', spans=())]}\n"
    )
    (toy / "more.py").write_text(reader.replace("ID", "more-1"), "utf-8")

    run_folder = prepare(toy)

    assert [r.id for r in read_records(run_folder / "train.jsonl")][-1] == "more-1"
    assert (run_folder / "kept.txt").read_text("utf-8") == "for the scorer"

    (toy / "more.py").write_text(reader.replace("ID", "train-1"), "utf-8")
    with pytest.raises(InvalidRecord, match="'train-1'"):
        prepare(toy)


def test_a_run_that_fails_writes_no_records(toy: Path) -> None:
    change_settings(toy, ", PET: drop", "")
    with pytest.raises(InvalidRecord, match="'PET' has no entry"):
        prepare(toy)
    assert list(toy.glob("runs/prepare/*/*.jsonl")) == []


@pytest.mark.parametrize(
    ("returned", "problem"),
    [
        ("{'dev': []}", "returned the part dev"),
        ("{'train': [], 'test': []}", "hold no records"),
    ],
)
def test_an_unknown_part_or_no_record_at_all_is_refused(
    returned: str, problem: str, toy: Path
) -> None:
    reader = f"def read_people(folder, run_folder):\n    return {returned}\n"
    (toy / "reader.py").write_text(reader, "utf-8")
    with pytest.raises(InvalidSettings, match=problem):
        prepare(toy)


def test_a_dataset_with_a_test_part_alone_is_prepared(toy: Path) -> None:
    reader = (
        "from token_classification.records import Record\n"
        "def read_people(folder, run_folder):\n"
        "    return {'test': [Record('only', 'It snowed.', spans=())]}\n"
    )
    (toy / "reader.py").write_text(reader, "utf-8")
    run_folder = prepare(toy)
    assert [r.id for r in read_records(run_folder / "test.jsonl")] == ["only"]
    assert read_records(run_folder / "train.jsonl") == []


def test_the_command_prints_the_run_folder_or_the_mistake(
    toy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["prepare", "--use-case", str(toy)]) == 0
    assert (Path(capsys.readouterr().out.strip()) / "train.jsonl").is_file()

    change_settings(toy, "name: toy", "nam: toy")
    assert main(["prepare", "--use-case", str(toy)]) == 1
    assert "unknown key: nam" in capsys.readouterr().err
