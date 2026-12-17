# The contract

The types every part of the pipeline shares, the files the commands pass between them, and
the run folder. The code is in `token_classification/`.

## The span and the record

```python
@dataclass(frozen=True)
class Span:
    start: int  # the first character of the span
    end: int  # one past its last character
    label: str  # one of the use case's classes
    score: float | None = None  # predictions only; each predictor says what it means


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    question: str | None = None
    spans: tuple[Span, ...] | None = None  # None: unlabelled. (): labelled, no spans
    group: str | None = None  # None: the record is its own group
```

Rules, each with a test:

1. **Offsets** count Python characters (code points) of `text` exactly as the dataset
   gives it. Nothing normalizes, strips or re-encodes the text between the reader and the
   scorer.
2. **A span** has `0 <= start < end <= len(text)`, and its label is one of the use case's
   classes.
3. **Spans of one record do not overlap.** Two spans may touch. A record's own spans have
   no score.
4. **Labelled or not.** `spans` of `None` means the record is unlabelled. An empty tuple
   means it is labelled and has no spans. The two are never treated alike.
5. **The question** is set per use case. When the use case's settings say records have a
   question, every record has a non-empty one. Otherwise no record has one. A record that
   disagrees is refused.
6. **The group** ties together records that share a text, such as several questions about
   one context. A split and a resampling keep a group on one side.
7. **Ids** are unique within a file of records.

`check_record` in `records.py` applies rules 2 to 5 to one record, and `check_records`
adds rule 7. `check_spans` applies rules 2 and 3 alone, for the spans a predictor
returns. `check_labelled` refuses an unlabelled record where labels are needed. All four
raise `InvalidRecord` with the record's id and the rule that failed.

## The predictor

```python
class Predictor(Protocol):
    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the spans of each record, in the records' order."""


class Fit(Protocol):  # of a predictor that is trained before it is loaded
    def __call__(
        self,
        train: Sequence[Record],
        development: Sequence[Record],
        settings: Mapping[str, Any],
        classes: Sequence[str],
        folder: Path,
    ) -> Sequence[float]:
        """Train on the records and write everything a load needs into the folder.

        Returns the training loss of each epoch, or an empty list for a fit without one.
        """
```

- A predictor reads a record's `text` and `question` only. Predict passes it records with
  `spans` set to `None`, so it cannot read labels. `predict_spans` in `predict.py` does
  this for every caller.
- The spans a predictor returns follow rules 2 and 3 above, and a score is a finite number.
  Predict checks them and fails with the record's id when they do not.
- A predictor is made by a function the use case's settings name:
  `load(folder: Path | None, settings, classes) -> Predictor`. A predictor with no fit,
  such as rules, is loaded with `folder` of `None`. The load function of a predictor that
  needs a fit raises `InvalidSettings` for `None`, naming `--fit-run`.
- A predictor that is trained first has a fit function too, named by `predictor.fit`. A
  use case whose predictor has none leaves the key out, and the Fit command refuses it.
- A predictor that uses thresholds sets them on the development records during fit and
  writes them into its folder. Loading applies them. Evaluate never sets one.
- What is inside a predictor does not show here: tokens, tags, windows and probabilities
  belong to the tagger and are in [tagger.md](tagger.md).

## The files

Records and predictions are JSON Lines files, one JSON object per line, in UTF-8.

A record's line:

```json
{"id": "doc-1", "text": "Ann lives in Oslo.", "group": "doc-1",
 "spans": [{"start": 0, "end": 3, "label": "PERSON"}]}
```

A key that is `None` is left out of the line, so an unlabelled record has no `spans` key.

A prediction's line holds the record's id and its spans:

```json
{"id": "doc-1", "spans": [{"start": 0, "end": 3, "label": "PERSON", "score": 0.98}]}
```

`read_records`, `write_records`, `read_predictions` and `write_predictions` in
`record_files.py` are the only code that reads or writes these files. A line that does not
have this shape raises `InvalidFile` with the file and the line's number.

## The commands

`uv run python -m token_classification <command> --use-case <folder>` runs a command and
prints its run folder. `fit` takes `--prepare-run <run folder>`, and `--trial` for the
trial described in [training-runs.md](training-runs.md). `predict` takes
`--records <file>` and, for a fitted predictor, `--fit-run <run folder>`. `evaluate` takes
`--records <file>` and `--predictions <file>`.

| Command | Reads | Writes into its run folder |
|---|---|---|
| `prepare` | The use case's datasets, through its readers | `train.jsonl`, `development.jsonl`, `test.jsonl`, and any file a reader keeps beside them |
| `fit` | `train.jsonl` and `development.jsonl` of a prepare run | `predictor/`, the folder the predictor loads from |
| `fit --trial` | The same | The records it took, the files a reader kept, `predictor/`, and `trial.json` when the trial passed |
| `predict` | A file of records and, for a fitted predictor, a fit run | `predictions.jsonl` |
| `evaluate` | A file of labelled records and a `predictions.jsonl` | `metrics.json` and `errors.jsonl` |

- `evaluate` refuses predictions whose ids are missing, extra or repeated against the
  records. A record with no prediction is an error, never an empty prediction.
- `evaluate` and `fit` refuse a record that is unlabelled.
- `fit` takes `--seed`, which replaces the `seed` of the predictor's settings.
- The fit on a rented GPU is a command of its own and also writes a run folder, which
  [training-runs.md](training-runs.md) describes.
- The tagger's export and its timing are commands of their own. Each also writes a run
  folder, which [tagger.md](tagger.md) describes.

## The run folder

Every command writes `runs/<command>/<date>-<time>-<name>/` under the use case folder, with
`trial` as the command of a trial. The folder holds:

- `settings.yaml`: the use case's settings as the command read them.
- `run.json`: the command, its arguments, the git commit, the seed (Fit's `--seed`, or
  else the `seed` in the settings of the predictor that is fitted, `null` when the run has
  none), the versions of the installed packages, and the run folders it read from.
- The command's results, as in the table above.

The seed of a split by group is the dataset's, in `settings.yaml`. A command that fails
may leave its run folder behind, without its results.

A run folder is never written twice: a second run in the same second gets `-2` at the end
of its name. `runs/` is git-ignored.
