"""Reads TAB, the Text Anonymization Benchmark: court cases with the spans to mask."""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from token_classification.record_files import InvalidFile, write_lines
from token_classification.records import Record, Span

_FILES = {
    "train": "echr_train.json",
    "development": "echr_dev.json",
    "test": "echr_test.json",
}
_MASKED = {"DIRECT": True, "QUASI": True, "NO_MASK": False}


def read_tab(folder: Path, run_folder: Path) -> dict[str, list[Record]]:
    """Return the documents by part, and write their mentions to `annotations.jsonl`.

    Several people annotated some of the documents, each alone, and the benchmark takes
    them all as right. So a record is one document as one person annotated it, and its
    group is the document. A line of `annotations.jsonl` holds a record's id, its
    annotator and every mention that person marked, in the dataset's order.

    This refuses a missing file, a mention whose words are not at its offsets and one of
    an unknown identifier type. It does not try to cover every possible file, since
    Prepare checks the hash of the download.
    """
    parts: dict[str, list[Record]] = {}
    lines = []
    for part, file_name in _FILES.items():
        parts[part] = []
        for document in json.loads(_find_file(folder, file_name).read_text("utf-8")):
            doc_id, text = document["doc_id"], document["text"]
            for annotator, marked in document["annotations"].items():
                record_id = f"{doc_id}/{annotator}"
                mentions = [
                    _read_mention(mention, text, record_id)
                    for mention in marked["entity_mentions"]
                ]
                spans = _merge_masks(mentions)
                parts[part].append(Record(record_id, text, spans=spans, group=doc_id))
                lines.append(
                    {"id": record_id, "annotator": annotator, "mentions": mentions}
                )
    write_lines(run_folder / "annotations.jsonl", lines)
    return parts


def _find_file(folder: Path, name: str) -> Path:
    """Return the file, which the unpacked download has in a folder of its own."""
    found = list(folder.glob(f"**/{name}"))
    if len(found) != 1:
        raise InvalidFile(f"{folder} holds {len(found)} files named {name}, not one")
    return found[0]


def _read_mention(
    mention: Mapping[str, Any], text: str, record_id: str
) -> dict[str, Any]:
    """Return what is kept of a mention."""
    start, end = mention["start_offset"], mention["end_offset"]
    name = f"{record_id}: the mention {mention['entity_mention_id']}"
    if text[start:end] != mention["span_text"]:
        raise InvalidFile(f"{name} is not at its offsets")
    if mention["identifier_type"] not in _MASKED:
        raise InvalidFile(f"{name} has the identifier type {mention['identifier_type']}")
    return {
        "start": start,
        "end": end,
        "entity": mention["entity_id"],
        "entity_type": mention["entity_type"],
        "identifier_type": mention["identifier_type"],
    }


def _merge_masks(mentions: Iterable[Mapping[str, Any]]) -> tuple[Span, ...]:
    """Return the spans to mask. Mentions that overlap become one span."""
    merged: list[Span] = []
    masked = (m for m in mentions if _MASKED[m["identifier_type"]])
    for start, end in sorted((m["start"], m["end"]) for m in masked):
        if merged and start < merged[-1].end:
            before = merged.pop()
            start, end = before.start, max(before.end, end)
        merged.append(Span(start, end, "MASK"))
    return tuple(merged)
