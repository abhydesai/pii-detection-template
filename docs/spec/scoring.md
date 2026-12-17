# Scoring

A scorer is a swap point. The pipeline builds two that suit any use case. A use case with
a score of its own brings its own scorer and can call these beside it.

## The scorer

```python
def score(
    records: Sequence[Record],
    predictions: Mapping[str, Sequence[Span]],
    use_case: UseCase,
    records_folder: Path,
) -> Metrics:
    """Score the predictions against the records' spans."""
```

- A scorer gets whole records, so it can read the text and the group.
- Evaluate passes a scorer labelled records only, so a script that calls one refuses
  unlabelled records itself.
- `records_folder` is the folder of the file of records. For a file that Prepare wrote it
  is the prepare run, so a scorer finds there any file its reader kept.
- A scorer changes neither the records nor the predictions.
- `Metrics` holds, for each class and over all classes: the counts of true positives,
  false positives and false negatives, and precision, recall and F1, each with its
  interval. It is written to `metrics.json`, where an interval is `[low, high]` or `null`.
- A use case's own scorer can return an object of its own in place of `Metrics`. Evaluate
  calls only its `to_json()`, so a benchmark's own measures go into `metrics.json` too.
  The use case's `README.md` says which of them have an interval.
- `score_records` in `scoring/intervals.py` makes the `Metrics` and the intervals from a
  function that counts one record. Both scorers here are built on it.

## Counts and totals

- A class's precision, recall and F1 come from its counts summed over all records.
- **Micro** totals come from the counts summed over all classes. Published scores are
  micro totals.
- **Macro** totals are the plain mean of the classes' values.
- A ratio with nothing under it, such as the precision of a class that was never
  predicted, is reported as `null`, never as 0. The macro mean leaves it out.

## Exact match

In `scoring/exact_match.py`. A predicted span is a true positive when a label span of the
same record has the same start, end and class. Every other predicted span is a false
positive, and every label span with no such match is a false negative.

The counts equal those of `seqeval` in its default mode whenever both the label spans and
the predicted spans sit on a common set of word boundaries. A test checks this on random
spans over invented words.

## Character level

In `scoring/character_level.py`. For each record and class, the label spans and the
predicted spans are each taken as a set of character positions.

- True positives: the positions in both sets.
- False positives: the positions predicted and not labelled.
- False negatives: the positions labelled and not predicted.

No position is counted twice, and how a predictor splits a stretch of characters into
spans does not change the counts. Exact match is the scorer that shows whether the spans
are cut in the right places.

## Intervals

Each precision, recall and F1 comes with a 95% interval from resampling. The unit that is
resampled is the group, so the records of one document stay together. The resampling uses
a fixed seed and the number of resamples the settings give. A value that is `null` in more
than 5% of the resamples has no interval, and neither has any value when all the records
are of one group. A macro mean has no interval when a class in it has none. Where a class has no value in a
few of the resamples, the macro mean of those resamples is over the other classes.

The interval covers the choice of test documents for one fitted predictor. The spread
between seeds of a training run is a separate number, reported by the training run.

## The file of missed and wrong spans

Evaluate writes `errors.jsonl`: one line for each false negative and each false positive
under exact match, with the record's id, the span, its class, the text of the span and the
characters around it. The number of characters around it is a setting, and 0 leaves the
text out for data that must not be copied.

```json
{"id": "doc-1", "error": "missed", "start": 0, "end": 3, "label": "PERSON",
 "before": "", "text": "Ann", "after": " lives in Oslo."}
```

`error` is `missed` for a false negative and `wrong` for a false positive. With 0
characters the line has no `before`, `text` or `after`.
