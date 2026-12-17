"""The Predict command: writes a predictor's spans for a file of records."""

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from token_classification.predictor import Predictor, load_predictor
from token_classification.record_files import read_records, write_predictions
from token_classification.records import (
    InvalidPredictions,
    InvalidRecord,
    Record,
    Span,
    check_records,
    check_spans,
)
from token_classification.run_folder import create_run_folder, find_run_folders
from token_classification.use_case import load_use_case


def predict(
    use_case_folder: Path, records_file: Path, fit_run: Path | None = None
) -> Path:
    """Write the spans of every record of the file, and return the run folder.

    This refuses a fit run with no predictor in it. It does not look into that folder,
    which is the predictor's own to check.
    """
    use_case = load_use_case(use_case_folder)
    records = read_records(records_file)
    check_records(records, use_case.classes, use_case.has_question)
    if fit_run is not None and not (fit_run / "predictor").is_dir():
        raise FileNotFoundError(f"{fit_run} has no folder named predictor")
    fitted = None if fit_run is None else fit_run / "predictor"
    predictor = load_predictor(use_case, use_case_folder, fitted)
    run_folder = create_run_folder(
        use_case_folder,
        "predict",
        use_case.name,
        {"use_case": use_case_folder, "records": records_file, "fit_run": fit_run},
        find_run_folders([records_file, fit_run]),
    )
    predictions = predict_spans(predictor, records, use_case.classes)
    ids = [record.id for record in records]
    write_predictions(
        run_folder / "predictions.jsonl", zip(ids, predictions, strict=True)
    )
    return run_folder


def predict_spans(
    predictor: Predictor, records: Sequence[Record], classes: Sequence[str]
) -> list[list[Span]]:
    """Return the predictor's spans for each record, checked. It is shown no labels.

    This covers a list of the wrong length and spans that break the contract, the usual
    faults of a new predictor. It does not check the type of everything returned.
    """
    predictions = predictor.predict([replace(record, spans=None) for record in records])
    if len(predictions) != len(records):
        raise InvalidPredictions(
            f"the predictor returned {len(predictions)} lists of spans "
            f"for {len(records)} records"
        )
    for record, spans in zip(records, predictions, strict=True):
        check_spans(record.id, record.text, spans, classes)
        if any(
            span.score is not None and not math.isfinite(span.score) for span in spans
        ):
            raise InvalidRecord(
                record.id, "a predicted span has a score that is no number"
            )
    return predictions
