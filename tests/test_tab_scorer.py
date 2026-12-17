"""TAB: the benchmark's measures on invented annotations with known answers."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from token_classification.evaluate import evaluate
from token_classification.prepare import prepare
from token_classification.record_files import (
    InvalidFile,
    read_records,
    write_lines,
    write_predictions,
)
from token_classification.records import Record, Span
from token_classification.scoring.metrics import Counts
from token_classification.use_case import REPO_ROOT, load_function, load_use_case

USE_CASE = REPO_ROOT / "use_cases" / "tab"
count: Any = load_function("scorer.py:count", USE_CASE)
score: Any = load_function("scorer.py:score", USE_CASE)

TEXT = "Ann Lee sued the Kingdom of Norway. Lee won in Oslo."


def mention(words: str, identifier_type: str, entity: str, text: str = TEXT) -> dict:
    """Return a line's mention of the words, at their last place in the text."""
    start = text.rindex(words)
    return {
        "start": start,
        "end": start + len(words),
        "entity": entity,
        "entity_type": "PERSON",
        "identifier_type": identifier_type,
    }


def masks(*words: str, text: str = TEXT) -> list[Span]:
    starts = [text.rindex(each) for each in words]
    return [Span(s, s + len(w), "MASK") for s, w in zip(starts, words, strict=True)]


def recall(masked: int, readable: int) -> Counts:
    return Counts(true_positives=masked, false_negatives=readable)


def test_an_entity_is_masked_only_when_each_of_its_mentions_is() -> None:
    mentions = [
        mention("Ann Lee", "DIRECT", "ann"),
        mention("Lee", "DIRECT", "ann"),
        mention("Oslo", "QUASI", "oslo"),
    ]
    found = count(TEXT, mentions, masks("Ann Lee", "won", "Oslo"))
    assert found == {
        "token_recall": recall(3, 1),
        "mention_recall": recall(2, 1),
        "direct_entity_recall": recall(0, 1),
        "quasi_entity_recall": recall(1, 0),
        "token_precision": Counts(true_positives=3, false_positives=1),  # "won"
    }
    found = count(TEXT, mentions, masks("Ann Lee", "Lee"))
    assert found["direct_entity_recall"] == recall(1, 0)


def test_an_entity_with_some_mentions_to_mask_is_counted_as_the_benchmark_does() -> None:
    # Its readable mention counts in the recall of mentions and not in that of entities,
    # and masking it is wrong. Its kind is that of its first mention.
    mentions = [mention("Ann Lee", "NO_MASK", "ann"), mention("Lee", "DIRECT", "ann")]
    found = count(TEXT, mentions, masks("Lee"))
    assert found["mention_recall"] == recall(1, 1)
    assert found["quasi_entity_recall"] == recall(1, 0)
    assert found["direct_entity_recall"] == Counts()
    found = count(TEXT, mentions, masks("Ann Lee"))
    assert found["token_precision"] == Counts(false_positives=2)
    only_readable = [mention("Oslo", "NO_MASK", "oslo")]
    assert count(TEXT, only_readable, [])["mention_recall"] == Counts()


@pytest.mark.parametrize(
    ("text", "annotated", "masked", "is_masked"),
    [
        (TEXT, "the Kingdom of Norway", ["Kingdom", "Norway"], True),
        (TEXT, "the Kingdom of Norway", ["Norway"], False),
        ("Mr Lee’s case", "Mr Lee’s", ["Lee"], True),
        ("case no. 12/7", "no. 12/7", ["12", "7"], True),
        ("by A. Lee", "A. Lee", ["Lee"], False),  # an initial is not the article
        ("by S. Lee", "S. Lee", ["Lee"], False),
        ("by V. Lee", "V. Lee", ["Lee"], False),
        ("Lee v. Norway", "Lee v. Norway", ["Lee", "Norway"], True),
    ],
)
def test_signs_and_words_that_say_little_may_stay_readable(
    text: str, annotated: str, masked: list[str], is_masked: bool
) -> None:
    found = count(
        text, [mention(annotated, "QUASI", "e", text)], masks(*masked, text=text)
    )
    assert found["quasi_entity_recall"] == recall(int(is_masked), int(not is_masked))


def test_the_scores_are_totals_over_the_annotators(tmp_path: Path) -> None:
    # The second annotator also masks Oslo, which the prediction does not.
    ann, oslo = mention("Ann Lee", "DIRECT", "a1"), mention("Oslo", "QUASI", "o2")
    annotations = {"d/1": [ann], "d/2": [ann, oslo]}
    write_lines(
        tmp_path / "annotations.jsonl",
        [{"id": name, "mentions": each} for name, each in annotations.items()],
    )
    records = [Record(name, TEXT, spans=(), group="d") for name in annotations]
    predictions = {name: masks("Ann Lee", "won") for name in annotations}
    use_case = load_use_case(USE_CASE)

    found = score(records, predictions, use_case, tmp_path).to_json()["benchmark"]

    # The two records are one document, which is drawn as one and so has no intervals.
    assert set(found.pop("intervals").values()) == {None}
    assert found == {
        "token_recall": 4 / 5,
        "mention_recall": 2 / 3,
        "direct_entity_recall": 1.0,
        "quasi_entity_recall": 0.0,
        "token_precision": 4 / 6,
        "token_f1": pytest.approx(8 / 11),
    }
    with pytest.raises(InvalidFile, match="no line for the record other"):
        score([Record("other", TEXT, spans=())], {"other": []}, use_case, tmp_path)
    with pytest.raises(InvalidFile, match="is not there"):
        score(records, predictions, use_case, tmp_path / "elsewhere")


@pytest.mark.parametrize(
    ("mentions", "masked", "f1"),
    [
        ([mention("Oslo", "QUASI", "oslo")], [], 0),
        ([mention("of", "QUASI", "of")], [], 0),  # it may stay readable
        ([mention("Oslo", "QUASI", "oslo")], ["won"], 0),
        ([], ["Oslo"], 0),
        ([], [], None),
    ],
)
def test_the_f1_is_null_only_with_nothing_to_mask_and_nothing_masked(
    tmp_path: Path, mentions: list[dict], masked: list[str], f1: int | None
) -> None:
    write_lines(tmp_path / "annotations.jsonl", [{"id": "d", "mentions": mentions}])
    given = ([Record("d", TEXT, spans=())], {"d": masks(*masked)})
    found = score(*given, load_use_case(USE_CASE), tmp_path).to_json()["benchmark"]
    assert found["token_f1"] == f1


def test_a_measure_has_an_interval_and_the_f1_has_none(tmp_path: Path) -> None:
    names = [str(number) for number in range(20)]
    mentions = [mention("Oslo", "QUASI", "oslo")]
    lines = [{"id": name, "mentions": mentions} for name in names]
    write_lines(tmp_path / "annotations.jsonl", lines)
    records = [Record(name, TEXT, spans=()) for name in names]
    predictions = {name: masks("Oslo") if int(name) % 2 else [] for name in names}
    found = score(records, predictions, load_use_case(USE_CASE), tmp_path).to_json()
    intervals = found["benchmark"]["intervals"]
    low, high = intervals["quasi_entity_recall"]
    assert low < 0.5 < high
    assert intervals["token_precision"] == (1, 1)
    assert intervals["direct_entity_recall"] is None
    assert "token_f1" not in intervals


def test_prepare_and_evaluate_run_with_the_settings_of_the_use_case(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "tab"
    ignored = shutil.ignore_patterns("data", "runs", "__pycache__")
    shutil.copytree(USE_CASE, folder, ignore=ignored)
    settings = yaml.safe_load((folder / "settings.yaml").read_text("utf-8"))
    for key in ("source", "sha256"):  # the files are put there by hand
        del settings["datasets"][0][key]
    (folder / "settings.yaml").write_text(yaml.safe_dump(settings), "utf-8")
    data = folder / "data" / "tab"
    data.mkdir(parents=True)
    for part in ("train", "dev", "test"):
        text = f"Ann Lee of the {part} case."
        marked = {
            "start_offset": 0,
            "end_offset": 7,
            "span_text": "Ann Lee",
            "identifier_type": "DIRECT",
            "entity_type": "PERSON",
            "entity_id": "e1",
            "entity_mention_id": "m1",
        }
        annotations = {"a1": {"entity_mentions": [marked]}}
        document = {"doc_id": part, "text": text, "annotations": annotations}
        (data / f"echr_{part}.json").write_text(json.dumps([document]), "utf-8")

    records_file = prepare(folder) / "test.jsonl"
    records = read_records(records_file)
    assert [(record.id, record.spans) for record in records] == [
        ("test/a1", (Span(0, 7, "MASK"),))
    ]
    predictions = tmp_path / "predictions.jsonl"
    write_predictions(predictions, [("test/a1", records[0].spans or ())])

    metrics = json.loads(
        (evaluate(folder, records_file, predictions) / "metrics.json").read_text("utf-8")
    )
    assert metrics["benchmark"]["direct_entity_recall"] == 1
    assert metrics["benchmark"]["quasi_entity_recall"] is None
    assert metrics["exact_match"]["micro"]["f1"] == 1
    assert metrics["character_level"]["micro"]["f1"] == 1
