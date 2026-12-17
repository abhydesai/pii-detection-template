"""Checks the exact-match counts of a file of predictions against those of `seqeval`.

`seqeval` counts spans in word tags, so a predicted span that starts or ends inside a word
has no equal there. Such a span is wrong, since every label sits on whole words. It is
counted on its own and added to the wrong spans of `seqeval`.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from seqeval.metrics.sequence_labeling import get_entities

from token_classification.record_files import read_predictions, read_records
from token_classification.records import Span, check_labelled
from token_classification.scoring.exact_match import count
from token_classification.scoring.metrics import Counts

type Bounds = Sequence[Sequence[int]]  # the start and the end of each word


def compare(records_file: Path, predictions_file: Path) -> tuple[Counts, Counts, int]:
    """Return the counts of the pipeline and of `seqeval`, and the spans inside a word.

    `words.jsonl`, which the reader writes, is read from the folder of the records. The
    files are the pipeline's own, so this does not check them again as Evaluate does.
    """
    records = read_records(records_file)
    check_labelled(records)
    predictions = dict(read_predictions(predictions_file))
    lines = (records_file.parent / "words.jsonl").read_text("utf-8").splitlines()
    words = {line["id"]: line["words"] for line in map(json.loads, lines)}
    ours = Counts()
    labelled_tags, predicted_tags = [], []
    inside_a_word = 0
    for record in records:
        labelled, predicted = record.spans or (), predictions[record.id]
        ours = sum(count(labelled, predicted).values(), ours)
        bounds = words[record.id]
        tags, lost = spans_to_word_tags(labelled, bounds)
        if lost:
            raise ValueError(f"record {record.id!r}: a label is not on whole words")
        labelled_tags.append(tags)
        tags, lost = spans_to_word_tags(predicted, bounds)
        predicted_tags.append(tags)
        inside_a_word += lost
    expected, found = set(get_entities(labelled_tags)), set(get_entities(predicted_tags))
    right = len(expected & found)
    theirs = Counts(right, len(found) - right, len(expected) - right)
    return ours, theirs, inside_a_word


def spans_to_word_tags(spans: Sequence[Span], bounds: Bounds) -> tuple[list[str], int]:
    """Return a tag per word, and how many spans start or end inside a word."""
    starts = {start: word for word, (start, _) in enumerate(bounds)}
    ends = {end: word for word, (_, end) in enumerate(bounds)}
    tags = ["O"] * len(bounds)
    lost = 0
    for span in spans:
        if span.start not in starts or span.end not in ends:
            lost += 1
            continue
        first, last = starts[span.start], ends[span.end]
        inside = [f"I-{span.label}"] * (last - first)
        tags[first : last + 1] = [f"B-{span.label}", *inside]
    return tags, lost


def main(arguments: Sequence[str] | None = None) -> int:
    """Print both counts, and return 1 when they differ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, metavar="FILE")
    parser.add_argument("--predictions", type=Path, required=True, metavar="FILE")
    given = parser.parse_args(arguments)
    ours, theirs, inside_a_word = compare(given.records, given.predictions)
    print(f"pipeline: {ours}")
    print(f"seqeval: {theirs}")
    print(f"predicted spans that start or end inside a word: {inside_a_word}")
    same = ours == theirs + Counts(0, inside_a_word, 0)
    print("the counts are the same" if same else "the counts differ")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
