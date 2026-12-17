"""Reads CoNLL-2003: a word per line with its tag, and a blank line after a sentence."""

from collections.abc import Iterator, Sequence
from pathlib import Path

from token_classification.record_files import InvalidFile, write_lines
from token_classification.records import Record, Span

_FILES = {"train": "train.txt", "development": "valid.txt", "test": "test.txt"}
_DOCUMENT = "-DOCSTART-"

# The words of a sentence, each with its tag, and the number of its document.
type _Sentence = tuple[int, list[tuple[str, str]]]


def read_conll2003(folder: Path, run_folder: Path) -> dict[str, list[Record]]:
    """Return the sentences by part, and write their words to `words.jsonl`.

    A record's text is the sentence's words with a space between them, and its group is
    its document. A line of `words.jsonl` holds a record's id, its document and the start
    and end of each of its words.
    """
    parts: dict[str, list[Record]] = {}
    lines = []
    for part, file_name in _FILES.items():
        parts[part] = []
        for number, (document, words) in enumerate(_sentences(folder / file_name), 1):
            record_id, group = f"{part}-{number}", f"{part}-{document}"
            bounds = _word_bounds([word for word, _ in words])
            parts[part].append(
                Record(
                    id=record_id,
                    text=" ".join(word for word, _ in words),
                    spans=tuple(tags_to_spans([tag for _, tag in words], bounds)),
                    group=group,
                )
            )
            lines.append({"id": record_id, "document": group, "words": bounds})
    write_lines(run_folder / "words.jsonl", lines)
    return parts


def tags_to_spans(
    tags: Sequence[str], bounds: Sequence[tuple[int, int]]
) -> Iterator[Span]:
    """Yield the spans of a sentence's tags.

    The dataset is published in two schemes, and this reads both. A span starts at a
    `B-`, and at an `I-` that does not continue a span of its class.
    """
    label, start, end = "", 0, 0
    for tag, (word_start, word_end) in zip(tags, bounds, strict=True):
        prefix, _, tag_label = tag.partition("-")
        if prefix == "I" and tag_label == label:
            end = word_end
            continue
        if label:
            yield Span(start, end, label)
        label, start, end = tag_label, word_start, word_end
    if label:
        yield Span(start, end, label)


def _word_bounds(words: Sequence[str]) -> list[tuple[int, int]]:
    bounds = []
    start = 0
    for word in words:
        bounds.append((start, start + len(word)))
        start += len(word) + 1
    return bounds


def _sentences(path: Path) -> Iterator[_Sentence]:
    """Yield the sentences of a file. A line that marks a document is not one.

    This refuses a file that is not in the dataset's format: a line without a word and a
    tag, a tag of another scheme, and a sentence before the first document. It does not
    try to cover every possible file, since Prepare checks the hash of the one it reads.
    """
    document = 0
    words: list[tuple[str, str]] = []
    # The line added at the end closes a last sentence that has no blank line after it.
    for number, line in enumerate([*path.read_text("utf-8").split("\n"), ""], start=1):
        columns = line.split()
        if not columns or columns[0] == _DOCUMENT:
            if words:
                yield document, words
            words = []
            document += bool(columns)
            continue
        tag = columns[-1]
        if len(columns) < 2 or not (tag == "O" or tag[:2] in ("B-", "I-") and tag[2:]):
            raise InvalidFile(f"{path}, line {number}: it has no word and tag")
        if not document:
            raise InvalidFile(f"{path}, line {number}: no {_DOCUMENT} is before it")
        words.append((columns[0], tag))
