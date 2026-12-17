# CoNLL-2003

Named entities in news text: people, organizations, locations and others. This use case
checks the training code. It trains the tagger on a dataset whose scores are widely
published, and compares the result with one of them.

## The target

| Target | Source | Seeds | Margin | Lowest passing mean |
|---|---|---|---|---|
| 91.38 micro F1 on the test set | BERT-base in arXiv 2212.09747, table 6, mean of five runs | 5 | 0.5 | 90.88 |

The run passes when the mean of the five seeds' micro F1 is 90.88 or higher. The target and
the margin were written before the run.

What the paper says of its training, and what `settings.yaml` has:

| | Paper | Here |
|---|---|---|
| Model | `BERTBase`, with no word on upper and lower case | `bert-base-cased` |
| Epochs | 10, keeping the best on the development set | The same |
| Learning rate | The best of 1e-5, 2e-5, 3e-5 and 5e-5 on the development set | 3e-5 |
| Batch size | The best of 8, 16 and 32 on the development set | 16 |

The learning rate and the batch size are from the paper's ranges and are not searched here.

## The data

Prepare downloads the dataset and checks its hash. The text belongs to Reuters and is for
research use, so it is not in the repo: `data/` and `runs/` are ignored by git.

| Part | Sentences | Entities |
|---|---|---|
| Training | 14,041 | 23,499 |
| Development | 3,250 | 5,942 |
| Test | 3,453 | 5,648 |

The counts are the published ones, and Prepare gives the same on the real files.

A record is a sentence, its words joined with single spaces. Its group is its document.

## Running it

```
uv run python -m token_classification prepare --use-case use_cases/conll2003
uv run python -m token_classification fit --use-case use_cases/conll2003 \
    --prepare-run <prepare run> --trial
uv run --env-file .env python -m reference.runpod.remote_fit \
    --use-case use_cases/conll2003 --seeds 1,2,3,4,5 --card "NVIDIA L4" --hours 3
```

The last command rents a GPU and costs money. `reference/runpod/README.md`
describes it. The Fit command without `--trial` trains on your own machine.

Each seed's predictions are then counted a second time with `seqeval`:

```
uv run python use_cases/conll2003/compare_with_seqeval.py \
    --records <prepare run>/test.jsonl \
    --predictions <remote-fit run>/seed-1/predict/predictions.jsonl
```

It prints both counts of each class and fails when they differ. `seqeval` counts tags of
whole words, so a predicted span that starts or ends inside a word has no equal there. The
script prints the number of such spans and counts each as a wrong span on both sides. A
few are expected, since the tagger takes `U.S.` as several words and the dataset as one. A
high number points to a fault in how tokens are mapped to characters.

## Results

The run has not been made.
