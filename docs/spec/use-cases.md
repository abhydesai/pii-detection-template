# Use cases

A use case is a folder under `use_cases/`. Adding one changes no file under
`token_classification/`. A use case of invented records, in `tests/use_cases/toy/`, runs
all four commands in the tests, so this holds on every change.

## What the folder holds

```
use_cases/conll2003/
    settings.yaml      the settings below
    README.md          what it is for, its target and its results
    reader.py          one function per dataset
    scorer.py          only where the use case scores in its own way
    ...                scripts of its own, such as a comparison with another scorer
    runs/              run folders, git-ignored
    data/              downloaded datasets, git-ignored
```

## The settings

`settings.yaml` is read into frozen dataclasses by `load_use_case` in `use_case.py`. A key
the dataclasses do not know, or a value of the wrong type, is an error before anything
runs.

```yaml
name: conll2003
classes: [PER, ORG, LOC, MISC]
has_question: false

datasets:
  - name: conll2003
    reader: reader.py:read_conll2003
    source: https://data.deepai.org/conll2003.zip # where the files come from
    sha256: "..."                                 # of the downloaded file
    licence: "Reuters text, for research use"
    split: official                               # official, or by_group
    label_map: {PER: PER, ORG: ORG, LOC: LOC, MISC: MISC}

predictor:
  fit: token_classification/tagger/fit.py:fit       # left out when it has no fit
  load: token_classification/tagger/predictor.py:load
  settings:
    encoder: google-bert/bert-base-cased
    ...

scorer: token_classification/scoring/exact_match.py:score

evaluation:                # may be left out; these are the defaults
  resamples: 1000          # for the intervals; at least 100
  characters_around: 30    # in errors.jsonl; 0 leaves the text out
```

- **`classes`** are the labels a span can have. Each has a name that is not empty, is given
  once and is not `drop`.
- **`reader`**, **`predictor.fit`**, **`predictor.load`** and **`scorer`** are a file and a
  function in it. A path is looked up in the use case folder first and then from the
  repo's root.
- **`label_map`** gives, for every label the dataset uses, the class it becomes or `drop`.
  A label of the dataset with no entry is an error, so no label is dropped silently.
- **`split`** of `official` keeps the dataset's own training, development and test parts.
  `by_group` splits by the records' groups with the dataset's `seed`, 1 when it gives
  none, and its `shares`, such as `{train: 0.8, development: 0.1, test: 0.1}`. It fails
  when one text appears in two parts, or when there are fewer groups than parts.
- **`source`** and **`sha256`** are both left out when a dataset is not downloaded. Its
  files are then put into `data/<name>/` by hand.

## Readers

```python
def read_conll2003(folder: Path, run_folder: Path) -> dict[str, list[Record]]:
    """Return the dataset's records by part: train, development, test."""
```

- A reader parses the dataset's own files from `folder`, which is `data/<name>/`. A reader
  never fetches anything.
- When that folder is missing, Prepare downloads the one file at `source` into it, and
  unpacks it there when the file's name in `source` ends in `.zip`. It checks the file's
  hash on every run. A file with another hash is refused.
- A reader returns the dataset's own labels. Prepare applies the label map and then checks
  every record.
- A reader may write files of its own into `run_folder`, the folder of the prepare run,
  for a scorer of its use case to read. The pipeline does not read them.
- The records of all the datasets go into the same three files. A dataset may leave a part
  out, such as one that has a test part alone. The check for one text in two parts is made
  within a dataset that is split by group, and not between datasets.

## CoNLL-2003

- **What it proves:** the training, the decoding and the exact-match scorer, against a
  score that is widely published.
- **Data:** the dataset comes as words with a tag each. The reader joins a sentence's
  words with single spaces to make the text, and turns the tags into spans. It keeps
  `words.jsonl` beside the records: each record's word boundaries and its document.
- **Group:** a record is a sentence and its group is its document, from the dataset's
  document markers.
- **Predictor:** the tagger on `bert-base-cased`.
- **Scores:** the exact-match scorer over all classes. After the run, the script
  `compare_with_seqeval.py` in the use case's folder scores the same predictions as word
  tags through `seqeval`, using `words.jsonl`. The two must give the same counts. A
  difference is a fault in the pipeline's scorer.
- **Spans inside a word:** a predicted span that starts or ends inside a word has no equal
  in word tags. The script reports their number and counts each as a wrong span on both
  sides. Some are expected, since the tagger takes `UK-US` or `U.S.` as several words
  and the dataset as one. The use case's `README.md` has their number for each seed. One
  far higher is a reason to look at the spans, since tokens mapped to the wrong characters
  would raise it too.
- **The target** is in the table below and in the use case's `README.md`, written before
  the paid run. The run passes when the mean over the seeds is at or above the lowest
  passing mean.

| Target | Source | Seeds | Margin | Lowest passing mean |
|---|---|---|---|---|
| 91.38 micro F1 on the test set | Plain fine-tuning of BERT-base, mean of five runs, arXiv 2212.09747 | 5 | 0.5 | 90.88 |

- The BERT paper's own figure is higher and fed document context, which this tagger does
  not. It is not the target.
- The dataset's text belongs to Reuters and is for research use. It is never committed,
  as a fixture or otherwise. The tests use invented sentences in the same file format.

## TAB, the Text Anonymization Benchmark

- **What it proves:** character offsets on real text, long documents cut into windows, and
  a use case that brings its own scorer.
- **Data:** court cases of the European Court of Human Rights, under the MIT licence, with
  the dataset's own training, development and test parts. Each annotation has character
  offsets, an entity type and whether it must be masked.
- **Record and group:** several people annotated some of the documents, each alone, and
  the benchmark takes them all as right. A record is one document as one person annotated
  it, and its group is the document. The paper describes its training in the same way,
  though its published script gives every copy of a document the last annotator's masks.
  Its scores on the test set are totals over the annotators.
- **Overlapping annotations:** where two annotations to mask overlap, the reader makes one
  span of them, which masks the same characters.
- **Classes:** one class, `MASK`, for a span an annotator marked as a direct or a quasi
  identifier. This is the task the benchmark's paper trains its baseline on.
- **Predictor:** the tagger on the encoder the paper's baseline uses. Presidio and GLiNER
  are scored beside it, each from a folder of its own, `use_cases/tab_presidio/` and
  `use_cases/tab_gliner/`.
- **Scores:** the benchmark's own measures of recall and precision, in the use case's
  `scorer.py`, with the two general scorers beside them. The use case's `README.md` says
  what each is. The reader keeps `annotations.jsonl` beside the records. A line has a
  record's id, its annotator and every annotation of that person, also those that are not
  to be masked, with its entity, its entity type and its identifier type. The benchmark's
  measures need them.
- **Words that may stay readable:** the benchmark's code finds them by part of speech with
  a language model. The scorer has a list of them, so it needs no model. The precision the
  paper weights with a second language model is not built.
- **The target** is in the table below and in the use case's `README.md`, written before
  the paid run. The F1 is worked out from the recall of 0.919 and the precision of 0.836
  in the paper's row for its fine-tuned baseline on the test set. It is the F1 because the
  paper weights its training towards recall and this tagger does not. The paper's own
  scores on the development set are higher in F1 without the weight, so a run that
  reproduces the paper is expected above the target, and the target has no margin. The use
  case's `README.md` has those scores beside the target.

| Target | Source | Seeds | Margin | Lowest passing mean |
|---|---|---|---|---|
| 0.876 token F1 on the test set | Longformer in table 8 of the benchmark's paper | 3 | None | 0.876 |
