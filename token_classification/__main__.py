"""The command line: `python -m token_classification <command> --use-case <folder>`."""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from token_classification.download import DownloadFailed
from token_classification.evaluate import evaluate
from token_classification.fit import fit
from token_classification.predict import predict
from token_classification.prepare import prepare
from token_classification.record_files import InvalidFile
from token_classification.records import InvalidPredictions, InvalidRecord
from token_classification.trial import TrialFailed, try_fit
from token_classification.use_case import InvalidSettings

# What the usual mistakes in the settings, the data or a path raise. Their messages say
# what is wrong, so they are shown alone. This does not try to cover every possible one:
# any other error keeps its traceback.
_MISTAKES = (
    InvalidSettings,
    InvalidRecord,
    InvalidFile,
    InvalidPredictions,
    DownloadFailed,
    TrialFailed,
    FileNotFoundError,
    IsADirectoryError,
    NotADirectoryError,
)


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one command, print its run folder and return the exit code."""
    parser = argparse.ArgumentParser(prog="python -m token_classification")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, run: Callable[..., Path], text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        command.add_argument(
            "--use-case",
            dest="use_case_folder",
            type=Path,
            required=True,
            metavar="FOLDER",
        )
        return command

    add("prepare", prepare, "Write a use case's datasets as files of records.")
    command = add("fit", _fit, "Train a predictor on the records of a prepare run.")
    command.add_argument("--prepare-run", type=Path, required=True, metavar="FOLDER")
    command.add_argument(
        "--trial",
        action="store_true",
        help="fit on a few records, then predict and evaluate on them",
    )
    command = add("predict", predict, "Write a predictor's spans for a file of records.")
    _add_file(command, "records")
    command.add_argument(
        "--fit-run",
        type=Path,
        metavar="FOLDER",
        help="the run folder of the fit that made the predictor, if it has one",
    )
    command = add("evaluate", evaluate, "Score predictions against labelled records.")
    _add_file(command, "records")
    _add_file(command, "predictions")

    given = vars(parser.parse_args(arguments))
    run = given.pop("run")
    del given["command"]
    try:
        run_folder = run(**given)
    except _MISTAKES as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(run_folder)
    return 0


def _fit(use_case_folder: Path, prepare_run: Path, trial: bool) -> Path:
    return (try_fit if trial else fit)(use_case_folder, prepare_run)


def _add_file(command: argparse.ArgumentParser, name: str) -> None:
    command.add_argument(
        f"--{name}", dest=f"{name}_file", type=Path, required=True, metavar="FILE"
    )


if __name__ == "__main__":
    sys.exit(main())
