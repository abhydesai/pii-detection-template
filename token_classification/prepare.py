"""The Prepare command: turns a use case's datasets into checked files of records."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from token_classification.download import get_dataset_folder
from token_classification.label_map import apply_label_map
from token_classification.record_files import write_records
from token_classification.records import Record, check_records
from token_classification.run_folder import create_run_folder
from token_classification.split_by_group import split_by_group
from token_classification.use_case import (
    PARTS,
    DatasetSettings,
    InvalidSettings,
    load_function,
    load_use_case,
)


def prepare(use_case_folder: Path) -> Path:
    """Write the records of every dataset by part, and return the run folder.

    The files are written once every record has passed its checks, so a record that is
    refused leaves none of them.
    """
    use_case = load_use_case(use_case_folder)
    # Before the downloads, so it copies the settings that were just read.
    run_folder = create_run_folder(
        use_case_folder, "prepare", use_case.name, {"use_case": use_case_folder}
    )
    sources = [
        (
            dataset,
            load_function(dataset.reader, use_case_folder),
            get_dataset_folder(dataset, use_case_folder / "data"),
        )
        for dataset in use_case.datasets
    ]
    parts: dict[str, list[Record]] = {part: [] for part in PARTS}
    for dataset, read, folder in sources:
        for part, records in _split(dataset, read(folder, run_folder)).items():
            parts[part].extend(apply_label_map(records, dataset.label_map))
    if not any(parts.values()):
        raise InvalidSettings("the datasets hold no records")
    for records in parts.values():
        check_records(records, use_case.classes, use_case.has_question)
    for part, records in parts.items():
        write_records(run_folder / f"{part}.jsonl", records)
    return run_folder


def _split(
    dataset: DatasetSettings, by_part: Mapping[str, Sequence[Record]]
) -> Mapping[str, Sequence[Record]]:
    """Return the records by part: the dataset's own parts, or a split by group."""
    if unknown := sorted(by_part.keys() - set(PARTS)):
        problem = f"its reader returned the part {unknown[0]}, not one of {PARTS}"
        raise InvalidSettings(f"dataset {dataset.name}: {problem}")
    if dataset.shares is None:
        return by_part
    records = [record for part in by_part.values() for record in part]
    return split_by_group(records, dataset.shares, dataset.seed)
