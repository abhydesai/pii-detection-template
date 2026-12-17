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
| 0.876 token F1 on the test set | 3 | 0.020 | 0.856 |

The run passes when the mean of the seeds' token F1 is 0.856 or higher. The target and the
margin were written before the run. The four other scores are reported beside the paper's
and decide nothing.

The test is on the F1 because the paper trains for recall: a token to mask that is missed
costs ten times as much in its loss as one masked without need. The tagger here has no such
weight, so it is expected to have a lower recall and a higher precision.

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
| `token_f1` | The harmonic mean of the token recall and the token precision |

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

## Results

The run has not been made yet.
