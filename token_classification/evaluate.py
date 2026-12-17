"""The Evaluate command: scores a file of predictions against labelled records."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from token_classification.record_files import read_predictions, read_records, write_lines
from token_classification.records import (
    InvalidPredictions,
    InvalidRecord,
    Record,
    Span,
    check_records,
    check_spans,
)
from token_classification.run_folder import create_run_folder, find_run_folders
from token_classification.scoring.errors import list_errors
from token_classification.use_case import UseCase, load_function, load_use_case


def evaluate(use_case_folder: Path, records_file: Path, predictions_file: Path) -> Path:
    """Write the scores of the use case's scorer, and return the run folder."""
    use_case = load_use_case(use_case_folder)
    records = read_records(records_file)
    _check_labelled(records, use_case)
    predictions = _match(records, read_predictions(predictions_file), use_case.classes)
    score = load_function(use_case.scorer, use_case_folder)
    # Before the scoring, so it copies the settings that were just read.
    run_folder = create_run_folder(
        use_case_folder,
        "evaluate",
        use_case.name,
        {
            "use_case": use_case_folder,
            "records": records_file,
            "predictions": predictions_file,
        },
        find_run_folders([records_file, predictions_file]),
    )
    # Resolved, so the files beside the records are found through a link to them.
    records_folder = records_file.resolve().parent
    metrics = score(records, predictions, use_case, records_folder)
    text = json.dumps(metrics.to_json(), indent=2, allow_nan=False) + "\n"
    (run_folder / "metrics.json").write_text(text, "utf-8")
    around = use_case.evaluation.characters_around
    write_lines(run_folder / "errors.jsonl", list_errors(records, predictions, around))
    return run_folder


def _check_labelled(records: Sequence[Record], use_case: UseCase) -> None:
    check_records(records, use_case.classes, use_case.has_question)
    for record in records:
        if record.spans is None:
            raise InvalidRecord(record.id, "it is unlabelled, so it cannot be scored")


def _match(
    records: Sequence[Record],
    predictions: Sequence[tuple[str, tuple[Span, ...]]],
    classes: Sequence[str],
) -> Mapping[str, tuple[Span, ...]]:
    """Return the spans by record id, refusing predictions made for other records.

    This covers ids that differ, and spans that do not fit the records' texts. It cannot
    tell a text that changed when the ids are the same and the spans still fit.
    """
    ids = Counter(record_id for record_id, _ in predictions)
    expected = {record.id for record in records}
    problems = {
        "are missing": expected - ids.keys(),
        "have no record": ids.keys() - expected,
        "are repeated": {record_id for record_id, times in ids.items() if times > 1},
    }
    for problem, found in problems.items():
        if found:
            raise InvalidPredictions(
                f"{len(found)} ids of the predictions {problem}, such as {min(found)!r}"
            )
    by_id = dict(predictions)
    for record in records:
        try:
            check_spans(record.id, record.text, by_id[record.id], classes)
        except InvalidRecord as error:
            raise InvalidPredictions(f"in the predictions, {error}") from error
    return by_id
