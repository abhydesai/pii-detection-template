"""The command line: `python -m token_classification <command> --use-case <folder>`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from token_classification.download import DownloadFailed
from token_classification.prepare import prepare
from token_classification.record_files import InvalidFile
from token_classification.records import InvalidRecord
from token_classification.use_case import InvalidSettings

# What a mistake in the settings, the data or a path raises. Its message says what is
# wrong, so it is shown alone. Any other error is a fault and keeps its traceback.
_MISTAKES = (
    InvalidSettings,
    InvalidRecord,
    InvalidFile,
    DownloadFailed,
    FileNotFoundError,
)


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one command, print its run folder and return the exit code."""
    parser = argparse.ArgumentParser(prog="python -m token_classification")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser(
        "prepare", help="write a use case's datasets as files of records"
    )
    prepare_parser.add_argument("--use-case", type=Path, required=True, metavar="FOLDER")
    given = parser.parse_args(arguments)
    try:
        run_folder = prepare(given.use_case)
    except _MISTAKES as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(run_folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
