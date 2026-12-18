# TAB

Personal information to mask in court cases. This use case shows the pipeline on PII: real
text with character offsets, documents longer than most encoders take, and a scorer of its
own. The dataset is the Text Anonymization Benchmark, described in Pilán and others,
"The Text Anonymization Benchmark (TAB)", Computational Linguistics 48(4), 2022.

## The target

The paper fine-tunes Longformer on the training set. Its scores on the test set, from
table 8, with the token F1 worked out here from the recall and the precision:

| | Token recall | Direct entity recall | Quasi entity recall | Token precision | Token F1 |
|---|---|---|---|---|---|
| The paper's Longformer | 0.919 | 1.000 | 0.916 | 0.836 | 0.876 |

| Target | Seeds | Margin | Lowest passing mean |
|---|---|---|---|
| 0.876 token F1 on the test set | 3 | None | 0.876 |

The run passes when the mean of the seeds' token F1 is 0.876 or higher, with the mean not
rounded. The target was written before the run. The four other scores are reported beside
the paper's and decide nothing.

The test is on the F1 because the paper trains for recall: a token to mask that is missed
costs ten times as much in its loss as one masked without need. The tagger here has no such
weight, so it is expected to have a lower recall and a higher precision.

The paper gives no test scores for a model trained without the weight. It does give both on
the development set, in table 7, again with the F1 worked out here:

| The paper's Longformer on the development set | Token recall | Token precision | Token F1 |
|---|---|---|---|
| With the weight, as in the target | **0.935** | 0.795 | 0.859 |
| Without it, as here | 0.860 | **0.925** | **0.891** |

<sub>Bold marks the better of the two numbers.</sub>

Without the weight the F1 is higher, 0.891 against 0.859. A run that reproduces the paper is
therefore expected above the target, so the target has no margin. The development scores of
the run are to be read beside the second row.

What the paper says of its training, and what `settings.yaml` has:

| | Paper | Here |
|---|---|---|
| Model | `longformer-base-4096` | The same |
| Window | 4,096 tokens | The same, with 128 tokens shared by two windows |
| Epochs | 2 | 2, keeping the best on the development set |
| Learning rate | 2e-5 | The same |
| Weight of a token to mask in the loss | 10 | 1 |

## The scores

`scorer.py` has the benchmark's measures. `metrics.json` holds them under `benchmark`, and
the two general scorers' results under `exact_match` and `character_level`.

| Measure | What it is |
|---|---|
| `token_recall` | The share of the annotated words that are masked |
| `mention_recall` | The share of the annotations that are masked whole |
| `direct_entity_recall` | The share of the direct identifiers, such as a name or a case number, with every mention masked |
| `quasi_entity_recall` | The same for quasi identifiers, such as a date or a place |
| `token_precision` | The share of the masked words that the annotator masked too |
| `token_f1` | The harmonic mean of the token recall and the token precision, 0 when nothing is masked, and `null` when there was also nothing to mask |

- The two recalls at the top count every annotation of a person, place or other entity of
  which at least one annotation is to be masked, as the benchmark's code does.
- `metrics.json` has a 95% interval for each measure except the token F1, under
  `intervals`.
- Where several people annotated a document, the scores are totals over them, as in the
  paper.
- Punctuation and words that say little, such as "the" and "of", may stay readable inside
  an annotation. The benchmark's code finds these words with a language model, and
  `scorer.py` with a list. On two sets of made-up predictions for the whole test set, the
  scorer and the benchmark's code gave the same direct entity recall and token precision,
  and differed by less than 0.001 in the other measures.
- The paper also weights the precision by how hard each word is to guess, with a second
  language model. The scorer leaves that out.

## The data

Prepare downloads the benchmark's repository at a fixed commit and checks its hash. The
dataset is under the MIT licence. It is not in the repo: `data/` and `runs/` are ignored by
git.

| Part | Documents | Records | Spans to mask |
|---|---|---|---|
| Training | 1,014 | 1,112 | 63,667 |
| Development | 127 | 541 | 20,263 |
| Test | 127 | 555 | 20,786 |

A record is one document as one person annotated it, so a document that five people
annotated is five records. Its group is the document. Annotations to mask that overlap are
one span.

## Running it

```
uv run python -m token_classification prepare --use-case use_cases/tab
uv run python -m token_classification fit --use-case use_cases/tab \
    --prepare-run <prepare run> --trial
uv run python -m token_classification fit --use-case use_cases/tab \
    --prepare-run <prepare run>
```

The results below come from three seeds on a rented GPU, after the trial, as
`reference/runpod/README.md` describes:

```
uv run --env-file .env python -m reference.runpod.remote_fit \
    --use-case use_cases/tab --seeds 1,2,3 --card "NVIDIA L4" --hours 5
```

## Baselines

Two predictors with no training, scored on the same test records. Presidio comes close to
its scores in the paper's table 6, and both are well below the target of 0.876.

| Test set | Token recall | Direct entity recall | Quasi entity recall | Token precision | Token F1 |
|---|---|---|---|---|---|
| Presidio in the paper, default mode | 0.707 | 0.460 | 0.758 | **0.761** | 0.733 |
| Presidio here | **0.752** | 0.487 | **0.761** | 0.752 | **0.752** |
| GLiNER here | 0.446 | **0.704** | 0.336 | 0.628 | 0.521 |

<sub>Bold marks the best number of each column.</sub><br>
<sub>The paper's token F1 is worked out here from its recall and precision.</sub><br>
<sub>Presidio 2.2.362 here with `en_core_web_lg` 3.8.0, and 2.2.23 in the paper.</sub>

Presidio here is close to the paper in every column. Like the paper's, it misses
most direct identifiers, since it has no type for a case number. GLiNER finds more of
them, 0.704, but leaves most quasi identifiers readable, with a recall of 0.336.

Each has a use case folder of its own beside this one, with `settings.yaml` only:

- `use_cases/tab_presidio/` runs Presidio's recognizers for English with every entity type
  they find except organizations, as in the paper's default mode.
- `use_cases/tab_gliner/` asks `knowledgator/gliner-pii-base-v1.0` for nine kinds of
  entity, taken from the benchmark's entity types, at the lowest score of 0.5 that the predictor takes when its settings give none.
  That score was not tuned.

Both are scored with `scorer.py` on the test records of this use case's prepare run:

```
uv run --group presidio python -m token_classification predict \
    --use-case use_cases/tab_presidio --records <prepare run>/test.jsonl
uv run python -m token_classification evaluate --use-case use_cases/tab_presidio \
    --records <prepare run>/test.jsonl --predictions <predict run>/predictions.jsonl
```

GLiNER's Predict runs with `uv run --no-dev --group gliner`, as
`docs/spec/rules-and-baselines.md` says. The spaCy model for Presidio is the release
`en_core_web_lg-3.8.0` at `https://github.com/explosion/spacy-models/releases`. The
settings name `use_cases/tab/data/models/en_core_web_lg-3.8.0`, which must be the folder
holding `config.cfg`: in the release's archive, that is the inner folder of that name.

The benchmark's own `evaluation.py` was run on both sets of predictions as well. Its five
measures differ from those of `scorer.py` by 0.002 or less.

## Results

The run passes. The mean token F1 of the three seeds on the test set is 0.896, above the
target of 0.876.

| Test set | Token recall | Direct entity recall | Quasi entity recall | Token precision | Token F1 |
|---|---|---|---|---|---|
| Seed 1 | 0.876 | 0.996 | 0.866 | 0.916 | 0.896 |
| Seed 2 | 0.882 | 0.992 | 0.874 | 0.912 | 0.897 |
| Seed 3 | 0.879 | 0.996 | 0.872 | 0.916 | 0.897 |
| Mean | 0.879 | 0.995 | 0.871 | **0.915** | **0.896** |
| Standard deviation | 0.003 | 0.002 | 0.004 | 0.002 | 0.001 |
| The paper's Longformer | **0.919** | **1.000** | **0.916** | 0.836 | 0.876 |

<sub>Bold marks the better of the mean and the paper's number.</sub><br>
<sub>The paper's token F1 is worked out here from its recall and precision.</sub><br>
<sub>Each mean is of the scores before rounding.</sub><br>
<sub>The standard deviation is that of a sample, over the three seeds.</sub>

The paper's model has the higher recall and this one the higher precision, 0.915 against
0.836, as expected of a tagger trained without the paper's weight on recall. The seeds are
close to each other: their token F1 is 0.896 or 0.897.

On the development set the run is to be read beside the paper's model trained without the
weight:

| Development set | Token recall | Token precision | Token F1 |
|---|---|---|---|
| Seed 1 | 0.875 | 0.920 | 0.897 |
| Seed 2 | 0.880 | 0.913 | 0.896 |
| Seed 3 | 0.879 | 0.919 | 0.898 |
| Mean | **0.878** | 0.917 | **0.897** |
| The paper's Longformer without the weight | 0.860 | **0.925** | 0.891 |

<sub>Bold marks the better of the mean and the paper's number.</sub><br>
<sub>Each mean is of the scores before rounding.</sub><br>
<sub>The development records were predicted on a laptop's CPU with each seed's model.</sub>

The mean token F1 on the development set, 0.897, is above the paper's 0.891 for its model
without the weight, with a higher recall and a lower precision.

The benchmark's own `evaluation.py`, run on the test predictions of seed 1, gives the same
recalls and precision as `scorer.py` to three decimals.

The run was made on 2026-12-17 at the commit `a34fe94`, on one NVIDIA L4, and took about
an hour and a half.
