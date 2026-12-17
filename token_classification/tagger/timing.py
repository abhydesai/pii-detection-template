"""Times an exported tagger on a CPU, from a record's text in to its spans out."""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from token_classification.command_line import run_and_print
from token_classification.predictor import Predictor
from token_classification.record_files import read_records
from token_classification.records import Record, check_records
from token_classification.run_folder import create_run_folder, find_run_folders
from token_classification.tagger.onnx_model import load_onnx_model
from token_classification.tagger.predictor import (
    ONNX_FILE,
    build_tagger,
    check_classes,
)
from token_classification.use_case import InvalidSettings, load_use_case

WARM_UP_RECORDS = 20
# The longest text of each group, in characters. Longer texts make a last group.
_LENGTHS = (100, 1_000, 10_000)


def time_prediction(
    use_case_folder: Path, fit_run: Path, records_file: Path, threads: int = 1
) -> Path:
    """Write how long the predictor takes for a record of the file; return the run folder.

    `fit_run` is the `full/` or the `8-bit/` of an export. Each record is predicted alone.
    This refuses a fit run that is not an export, and a file with no records. It does not
    check that the files of the export are whole.
    """
    if threads < 1:
        raise InvalidSettings(f"threads must be 1 or more, and it is {threads}")
    use_case = load_use_case(use_case_folder)
    records = read_records(records_file)
    check_records(records, use_case.classes, use_case.has_question)
    if not records:
        raise InvalidSettings(f"{records_file} has no records to time")
    folder = fit_run / "predictor"
    if not (folder / ONNX_FILE).is_file():
        raise InvalidSettings(
            f"{fit_run} has no exported predictor; give the full/ or 8-bit/ of an export"
        )
    check_classes(folder, use_case.classes)
    predictor = build_tagger(folder, load_onnx_model(folder, threads))
    run_folder = create_run_folder(
        use_case_folder,
        "timing",
        use_case.name,
        {
            "use_case": use_case_folder,
            "fit_run": fit_run,
            "records": records_file,
            "threads": threads,
        },
        find_run_folders([fit_run, records_file]),
    )
    seconds = time_each(predictor, records)
    report = {
        "threads": threads,
        "by_characters": summarize([len(record.text) for record in records], seconds),
    }
    text = json.dumps(report, indent=2) + "\n"
    (run_folder / "timing.json").write_text(text, "utf-8")
    return run_folder


def time_each(
    predictor: Predictor,
    records: Sequence[Record],
    clock: Callable[[], float] = time.perf_counter,
) -> list[float]:
    """Return the seconds each record takes, after a few that are not timed."""
    unlabelled = [replace(record, spans=None) for record in records]
    for record in unlabelled[:WARM_UP_RECORDS]:
        predictor.predict([record])
    seconds = []
    for record in unlabelled:
        start = clock()
        predictor.predict([record])
        seconds.append(clock() - start)
    return seconds


def summarize(
    lengths: Sequence[int], seconds: Sequence[float]
) -> dict[str, dict[str, float]]:
    """Return the median and the 95th percentile of each group of lengths, in ms.

    A group with no record is left out.
    """
    groups = np.searchsorted(_LENGTHS, lengths)
    names = [*(f"up to {length}" for length in _LENGTHS), f"over {_LENGTHS[-1]}"]
    summary = {}
    for number, name in enumerate(names):
        found = 1000 * np.asarray(seconds)[groups == number]
        if len(found):
            median, high = np.percentile(found, [50, 95])
            summary[name] = {
                "records": len(found),
                "median_ms": round(float(median), 3),
                "95th_percentile_ms": round(float(high), 3),
            }
    return summary


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the timing, print its run folder and return the exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m token_classification.tagger.timing", description=__doc__
    )
    for option, name, metavar in (
        ("--use-case", "use_case_folder", "FOLDER"),
        ("--fit-run", "fit_run", "FOLDER"),
        ("--records", "records_file", "FILE"),
    ):
        parser.add_argument(option, dest=name, type=Path, required=True, metavar=metavar)
    parser.add_argument("--threads", type=int, default=1, metavar="NUMBER")
    return run_and_print(time_prediction, vars(parser.parse_args(arguments)))


if __name__ == "__main__":
    sys.exit(main())
