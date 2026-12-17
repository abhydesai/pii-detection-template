"""Runs a command from the command line: prints its run folder, or its mistake."""

import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from token_classification.download import DownloadFailed
from token_classification.record_files import InvalidFile
from token_classification.records import InvalidPredictions, InvalidRecord
from token_classification.remote.provider import RemoteFailed
from token_classification.use_case import InvalidSettings


class CheckFailed(RuntimeError):
    """A command ran to its end, and its own check of the result failed."""


# What the usual mistakes in the settings, the data or a path raise. Their messages say
# what is wrong, so they are shown alone. This does not try to cover every possible one:
# any other error keeps its traceback.
_MISTAKES = (
    CheckFailed,
    InvalidSettings,
    InvalidRecord,
    InvalidFile,
    InvalidPredictions,
    DownloadFailed,
    RemoteFailed,
    FileNotFoundError,
    IsADirectoryError,
    NotADirectoryError,
)


def run_and_print(run: Callable[..., Path], arguments: Mapping[str, Any]) -> int:
    """Run the command, print its run folder and return the exit code."""
    try:
        run_folder = run(**arguments)
    except _MISTAKES as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(run_folder)
    return 0
