"""The Fit command: trains the predictor a use case names and writes its folder."""

from collections.abc import Sequence
from pathlib import Path

from token_classification.predictor import Fit
from token_classification.record_files import read_records
from token_classification.records import InvalidRecord, Record, check_records
from token_classification.run_folder import create_run_folder, find_run_folders
from token_classification.use_case import (
    InvalidSettings,
    UseCase,
    load_function,
    load_use_case,
)


def fit(use_case_folder: Path, prepare_run: Path) -> Path:
    """Fit on the training and development records, and return the run folder."""
    use_case = load_use_case(use_case_folder)
    fit_predictor = load_fit(use_case, use_case_folder)
    train = read_part(prepare_run, "train", use_case)
    development = read_part(prepare_run, "development", use_case)
    run_folder = create_fit_run_folder("fit", use_case, use_case_folder, prepare_run)
    fit_predictor(
        train,
        development,
        use_case.predictor.settings,
        use_case.classes,
        run_folder / "predictor",
    )
    return run_folder


def load_fit(use_case: UseCase, use_case_folder: Path) -> Fit:
    """Return the function that fits the use case's predictor, if it has one."""
    if use_case.predictor.fit is None:
        raise InvalidSettings("predictor.fit is not set, so there is nothing to fit")
    return load_function(use_case.predictor.fit, use_case_folder)


def read_part(prepare_run: Path, part: str, use_case: UseCase) -> Sequence[Record]:
    """Return the records of one part of a prepare run, refusing an unlabelled one.

    This covers a folder without the file and records that break the contract, the usual
    mistakes. It does not try to cover every possible file.
    """
    records = read_records(prepare_run / f"{part}.jsonl")
    check_records(records, use_case.classes, use_case.has_question)
    for record in records:
        if record.spans is None:
            raise InvalidRecord(record.id, "it is unlabelled, and a fit needs labels")
    return records


def create_fit_run_folder(
    command: str, use_case: UseCase, use_case_folder: Path, prepare_run: Path
) -> Path:
    """Create the run folder of a fit or a trial, with an empty `predictor/` in it."""
    run_folder = create_run_folder(
        use_case_folder,
        command,
        use_case.name,
        {"use_case": use_case_folder, "prepare_run": prepare_run},
        find_run_folders([prepare_run]),
        seed=use_case.predictor.settings.get("seed"),
    )
    (run_folder / "predictor").mkdir()
    return run_folder
