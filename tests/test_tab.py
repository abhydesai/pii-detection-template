"""TAB, the Text Anonymization Benchmark: the reader on invented documents."""

import json
from pathlib import Path
from typing import Any

import pytest

from token_classification.record_files import InvalidFile
from token_classification.records import Record, Span, check_records
from token_classification.use_case import REPO_ROOT, load_function, load_use_case

USE_CASE = REPO_ROOT / "use_cases" / "tab"
read_tab = load_function("reader.py:read_tab", USE_CASE)

TEXT = "😀 Ann Lee, born in Oslo, sued Norway."


def mention(words: str, identifier_type: str, entity: str) -> dict[str, Any]:
    """Return a mention as the dataset writes it, at the words' place in the text."""
    start = TEXT.index(words)
    return {
        "entity_type": "PERSON",
        "entity_mention_id": f"{entity}_m",
        "start_offset": start,
        "end_offset": start + len(words),
        "span_text": words,
        "edit_type": "check",
        "identifier_type": identifier_type,
        "entity_id": entity,
        "confidential_status": "NOT_CONFIDENTIAL",
    }


def write_dataset(folder: Path, annotations: dict[str, list[dict[str, Any]]]) -> Path:
    """Write the three files where the unpacked download has them, a document in each."""
    unpacked = folder / "benchmark-abc"
    unpacked.mkdir()
    for part in ("train", "dev", "test"):
        document = {
            "doc_id": f"{part}-7",
            "text": TEXT,
            "dataset_type": part,
            "annotations": {
                name: {"entity_mentions": mentions}
                for name, mentions in annotations.items()
            },
        }
        (unpacked / f"echr_{part}.json").write_text(json.dumps([document]), "utf-8")
    return folder


def test_the_settings_can_be_loaded() -> None:
    assert load_use_case(USE_CASE).classes == ("MASK",)


@pytest.mark.parametrize("baseline", ["tab_presidio", "tab_gliner"])
def test_the_baselines_settings_can_be_loaded(baseline: str) -> None:
    use_case = load_use_case(REPO_ROOT / "use_cases" / baseline)
    assert use_case.classes == load_use_case(USE_CASE).classes


def test_each_annotators_masks_are_a_record_of_the_document(tmp_path: Path) -> None:
    first = [mention("Ann Lee", "DIRECT", "e1"), mention("Norway", "NO_MASK", "e2")]
    second = [mention("Oslo", "QUASI", "e3"), mention("Ann Lee", "DIRECT", "e4")]
    dataset = write_dataset(tmp_path, {"a1": first, "a2": second})

    parts = read_tab(dataset, tmp_path)

    name, place = Span(2, 9, "MASK"), Span(19, 23, "MASK")
    assert list(parts) == ["train", "development", "test"]
    assert parts["development"] == [
        Record("dev-7/a1", TEXT, spans=(name,), group="dev-7"),
        Record("dev-7/a2", TEXT, spans=(name, place), group="dev-7"),
    ]


def test_masks_that_overlap_become_one_and_masks_that_touch_stay_two(
    tmp_path: Path,
) -> None:
    mentions = [
        mention("Lee, born", "QUASI", "e1"),
        mention("Ann Lee", "DIRECT", "e2"),
        mention("born", "QUASI", "e3"),  # inside the first
        mention(" in", "QUASI", "e4"),
    ]
    parts = read_tab(write_dataset(tmp_path, {"a1": mentions}), tmp_path)
    assert parts["test"][0].spans == (Span(2, 15, "MASK"), Span(15, 18, "MASK"))
    check_records(parts["test"], ["MASK"], has_question=False)


def test_the_annotations_file_keeps_every_mention_as_the_dataset_has_it(
    tmp_path: Path,
) -> None:
    mentions = [mention("Norway", "NO_MASK", "e2"), mention("Ann", "DIRECT", "e1")]
    read_tab(write_dataset(tmp_path, {"a1": mentions}), tmp_path)
    lines = (tmp_path / "annotations.jsonl").read_text("utf-8").splitlines()
    kept = {line["id"]: line for line in map(json.loads, lines)}
    assert list(kept) == ["train-7/a1", "dev-7/a1", "test-7/a1"]
    assert kept["test-7/a1"] == {
        "id": "test-7/a1",
        "annotator": "a1",
        "mentions": [
            {
                "start": start,
                "end": end,
                "entity": entity,
                "entity_type": "PERSON",
                "identifier_type": identifier_type,
            }
            for start, end, entity, identifier_type in [
                (30, 36, "e2", "NO_MASK"),
                (2, 5, "e1", "DIRECT"),
            ]
        ],
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"start_offset": 3}, "is not at its offsets"),
        ({"identifier_type": "MAYBE"}, "has the identifier type MAYBE"),
    ],
)
def test_a_mention_that_cannot_be_right_is_refused(
    change: dict[str, Any], message: str, tmp_path: Path
) -> None:
    wrong = mention("Ann Lee", "DIRECT", "e1") | change
    dataset = write_dataset(tmp_path, {"a1": [wrong]})
    with pytest.raises(InvalidFile, match=message):
        read_tab(dataset, tmp_path)


def test_a_dataset_without_one_of_its_files_is_refused(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path, {"a1": []})
    (tmp_path / "benchmark-abc" / "echr_dev.json").unlink()
    with pytest.raises(InvalidFile, match=r"echr_dev\.json"):
        read_tab(dataset, tmp_path)
