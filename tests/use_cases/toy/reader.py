"""Reads the toy dataset: one text per line, its spans marked as `[Ann|NAME]`."""

import re
from pathlib import Path

from token_classification.records import Record, Span

MARK = re.compile(r"\[([^|\]]+)\|([A-Z]+)\]")


def read_people(folder: Path, run_folder: Path) -> dict[str, list[Record]]:
    """Return the dataset's records by part, one file per part. It keeps no file."""
    return {
        part: [
            read_marked_text(f"{part}-{number}", line)
            for number, line in enumerate(
                (folder / f"{part}.txt").read_text("utf-8").splitlines(), start=1
            )
        ]
        for part in ("train", "development", "test")
    }


def read_marked_text(record_id: str, marked: str) -> Record:
    """Return the text without its marks, and the marks as spans.

    A mark that is not written as `[Ann|NAME]` stays in the text as it is.
    """
    text, spans, done = "", [], 0
    for mark in MARK.finditer(marked):
        text += marked[done : mark.start()]
        spans.append(Span(len(text), len(text) + len(mark[1]), mark[2]))
        text += mark[1]
        done = mark.end()
    return Record(record_id, text + marked[done:], spans=tuple(spans))
