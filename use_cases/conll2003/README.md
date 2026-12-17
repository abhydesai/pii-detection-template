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
script prints the number of such spans and counts each as a wrong span on both sides. Some
are expected, since the tagger takes `UK-US` or `U.S.` as several words and the dataset as
one. The seeds' table below has their number. One far higher is a reason to
look at the spans, since tokens mapped to the wrong characters would raise it too.

## Results

The run passes. The mean micro F1 of the five seeds on the test set is 91.15, above the
lowest passing mean of 90.88. The training code reproduces the published score within its
margin.

| Seed | Precision | Recall | Micro F1 | Spans that start or end inside a word |
|---|---|---|---|---|
| 1 | 90.41 | 91.96 | 91.18 | 33 |
| 2 | 90.66 | 92.25 | 91.44 | 37 |
| 3 | 90.24 | 91.87 | 91.05 | 46 |
| 4 | 90.29 | 91.91 | 91.09 | 38 |
| 5 | 89.94 | 92.00 | 90.96 | 61 |
| Mean | 90.31 | 92.00 | 91.15 | 43 |
| Standard deviation | 0.26 | 0.15 | 0.18 | 11 |

The seeds are close to each other: the lowest is seed 5 with 90.96 and the highest is
seed 2 with 91.44. Recall is above precision in every seed.

The mean of each class over the five seeds:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| PER | 96.00 | 95.88 | 95.94 |
| ORG | 87.92 | 91.03 | 89.45 |
| LOC | 93.04 | 93.09 | 93.07 |
| MISC | 77.50 | 82.74 | 80.03 |

MISC, the class of the other names, is the hardest, with an F1 of 80.03. People are found
best, with 95.94.

`seqeval` gives the same counts as the pipeline for each class in all five seeds.

The run was made on 2026-12-17 at the commit `b066665`, on one NVIDIA L4, and took about
an hour and a half. The tagger's code has changed a little since. Predicting the test set
again with the newer code gave the same spans for all five seeds.

### The export for a CPU

The model of seed 1, exported as `docs/spec/tagger.md` describes:

| Model | Size of its folder | Development micro F1 | Test micro F1 |
|---|---|---|---|
| Full | 413 MiB | **95.12** | 91.18 |
| 8-bit | **105 MiB** | 94.94 | **91.20** |

<sub>Bold marks the better of the two models.</sub>

The 8-bit model is a quarter of the size of the full one, and scores about the same on both
sets.

Milliseconds for a sentence of the test set, from text in to spans out, on the CPU of an
Apple M5 Pro:

| Threads | Model | Up to 100 characters: median | 95th percentile | 101 to 1,000 characters: median | 95th percentile |
|---|---|---|---|---|---|
| 1 | Full | 4.98 | **7.08** | 11.32 | **14.21** |
| 1 | 8-bit | **4.03** | 7.78 | **10.36** | 15.81 |
| 4 | Full | 4.07 | 5.09 | 7.76 | 9.74 |
| 4 | 8-bit | **2.57** | **4.34** | **5.92** | **8.55** |

<sub>Bold marks the better of the two models with the same number of threads.</sub>

With four threads the 8-bit model is faster in every column. With one thread it is faster
in the median and slower in the 95th percentile. The times, and the 8-bit model's scores,
can differ on another processor.
