"""Checks the exact-match counts of a file of predictions against those of `seqeval`.

`seqeval` counts spans in word tags, so a predicted span that starts or ends inside a word
has no equal there. Such a span is wrong, since every label sits on whole words. It is
added to the wrong spans of `seqeval`, and their number is printed.
"""

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from seqeval.metrics.sequence_labeling import get_entities

from token_classification.record_files import read_predictions, read_records
from token_classification.records import Span, check_labelled
from token_classification.scoring.exact_match import count
from token_classification.scoring.metrics import Counts

type Bounds = Sequence[Sequence[int]]  # the start and the end of each word
type CountsByClass = dict[str, Counts]


def compare(
    records_file: Path, predictions_file: Path
) -> tuple[CountsByClass, CountsByClass, int]:
    """Return the counts of the pipeline and of `seqeval`, and the spans inside a word.

    `words.jsonl`, which the reader writes, is read from the folder of the records. This
    refuses predictions of other records. The files are the pipeline's own, so it does
    not check them again as Evaluate does.
    """
    records = read_records(records_file)
    check_labelled(records)
    predictions = read_predictions(predictions_file)
    if sorted(i for i, _ in predictions) != sorted(record.id for record in records):
        raise ValueError("the predictions are not those of these records")
    predicted_spans = dict(predictions)
    lines = (records_file.parent / "words.jsonl").read_text("utf-8").splitlines()
    words = {line["id"]: line["words"] for line in map(json.loads, lines)}
    ours: CountsByClass = defaultdict(Counts)
    theirs: CountsByClass = defaultdict(Counts)
    labelled_tags, predicted_tags = [], []
    inside_a_word = 0
    for record in records:
        labelled, predicted = record.spans or (), predicted_spans[record.id]
        for label, counts in count(labelled, predicted).items():
            ours[label] += counts
        bounds = words[record.id]
        tags, lost = spans_to_word_tags(labelled, bounds)
        if lost:
            raise ValueError(f"record {record.id!r}: a label is not on whole words")
        labelled_tags.append(tags)
        tags, lost = spans_to_word_tags(predicted, bounds)
        predicted_tags.append(tags)
        inside_a_word += len(lost)
        for span in lost:
            theirs[span.label] += Counts(false_positives=1)
    expected, found = set(get_entities(labelled_tags)), set(get_entities(predicted_tags))
    for label, *_ in expected & found:
        theirs[label] += Counts(true_positives=1)
    for label, *_ in found - expected:
        theirs[label] += Counts(false_positives=1)
    for label, *_ in expected - found:
        theirs[label] += Counts(false_negatives=1)
    return ours, theirs, inside_a_word


def spans_to_word_tags(
    spans: Sequence[Span], bounds: Bounds
) -> tuple[list[str], list[Span]]:
    """Return a tag per word, and the spans that start or end inside a word."""
    starts = {start: word for word, (start, _) in enumerate(bounds)}
    ends = {end: word for word, (_, end) in enumerate(bounds)}
    tags = ["O"] * len(bounds)
    lost = []
    for span in spans:
        if span.start not in starts or span.end not in ends:
            lost.append(span)
            continue
        first, last = starts[span.start], ends[span.end]
        inside = [f"I-{span.label}"] * (last - first)
        tags[first : last + 1] = [f"B-{span.label}", *inside]
    return tags, lost


def main(arguments: Sequence[str] | None = None) -> int:
    """Print both counts of each class, and return 1 when they differ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, metavar="FILE")
    parser.add_argument("--predictions", type=Path, required=True, metavar="FILE")
    given = parser.parse_args(arguments)
    ours, theirs, inside_a_word = compare(given.records, given.predictions)
    for label in sorted(ours | theirs):
        print(f"{label}, pipeline: {ours.get(label)}")
        print(f"{label}, seqeval:  {theirs.get(label)}")
    print(f"predicted spans that start or end inside a word: {inside_a_word}")
    same = ours == theirs
    print("the counts are the same" if same else "the counts differ")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
