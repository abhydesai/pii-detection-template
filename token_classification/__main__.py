"""The command line: `python -m token_classification <command> --use-case <folder>`."""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from token_classification.command_line import run_and_print
from token_classification.evaluate import evaluate
from token_classification.fit import fit
from token_classification.predict import predict
from token_classification.prepare import prepare
from token_classification.trial import try_fit
from token_classification.use_case import InvalidSettings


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
    command.add_argument(
        "--seed", type=int, help="the seed, in place of the one in the settings"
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
    return run_and_print(run, given)


def _fit(use_case_folder: Path, prepare_run: Path, trial: bool, seed: int | None) -> Path:
    if not trial:
        return fit(use_case_folder, prepare_run, seed)
    if seed is not None:
        raise InvalidSettings("a trial takes the seed of the settings, so no --seed")
    return try_fit(use_case_folder, prepare_run)


def _add_file(command: argparse.ArgumentParser, name: str) -> None:
    command.add_argument(
        f"--{name}", dest=f"{name}_file", type=Path, required=True, metavar="FILE"
    )


if __name__ == "__main__":
    sys.exit(main())
