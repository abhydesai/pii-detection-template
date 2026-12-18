# PII Detection Template

A template for detecting personal information (PII) in your own text, with your own PII
types, and for measuring how well it is detected. It takes a text and returns spans, each
a start, an end and a class. A span is a piece of personal information, and its class is
the PII type, such as a name, an address or a phone number.

You describe your use case in a folder: its PII types, its datasets and how to read them.
Four commands prepare the data, fit a predictor, predict and evaluate. A predictor can be
a trained model, rules, or several joined. The code of the pipeline holds nothing about a
PII type or a dataset.

![The four commands and the files between them, the swap points, and the inside of the predictor](docs/images/architecture.svg)

The repo scores two datasets:

- **TAB**, the Text Anonymization Benchmark, is its PII use case: personal information in
  court cases.
- **CoNLL-2003**, a dataset of named entities, is only a check that the training code
  reproduces a published score.

The project is a template: a small working project to start from. `docs/SPEC.md` says
how it works.

## Set up

It needs [uv](https://docs.astral.sh/uv/), which installs Python and the packages.

```
uv sync
```

The checks also need Node.js and [gitleaks](https://github.com/gitleaks/gitleaks).
`npm run check` runs the formatter, the linter, the type checker, the secrets scan and
the tests. `uv run lefthook install` sets up the pre-commit hook.
The hooks for Claude Code in `.claude/settings.json` need `jq`.

## The four commands

Each command reads files and writes a run folder under the use case's `runs/`, with a copy
of its settings and its results. It prints that folder when it ends.

```
uv run python -m pii_detection prepare --use-case use_cases/tab
uv run python -m pii_detection fit --use-case use_cases/tab \
    --prepare-run <prepare run> --trial
uv run python -m pii_detection fit --use-case use_cases/tab \
    --prepare-run <prepare run>
uv run python -m pii_detection predict --use-case use_cases/tab \
    --records <prepare run>/test.jsonl --fit-run <fit run>
uv run python -m pii_detection evaluate --use-case use_cases/tab \
    --records <prepare run>/test.jsonl --predictions <predict run>/predictions.jsonl
```

1. **Prepare** reads the datasets, downloading one that is missing, and writes the
   training, development and test records.
2. **Fit** trains the predictor. With `--trial` it fits on a few records, then predicts
   and evaluates on them, as a check before a long run.
3. **Predict** writes the predictor's spans for a file of records, labelled or not.
4. **Evaluate** scores the predictions against labelled records with the use case's
   scorer.

## Adding a use case

A use case is a folder under `use_cases/`, and adding one changes no file of the pipeline.
It holds:

- `settings.yaml`: the PII types, the datasets, the predictor and the scorer.
- `reader.py`: one function per dataset that turns its files into records.
- `scorer.py`, only when the use case scores in a way of its own, as TAB does.

`docs/spec/use-cases.md` describes each part. `tests/use_cases/toy/` is the smallest one,
with invented records, and the tests run all four commands on it.

## Results

| Use case | Score on the test set | Target | Seeds | Mean of the seeds | Passes |
|---|---|---|---|---|---|
| TAB | Token F1 | 0.876 | 3 | 0.896 | Yes |
| CoNLL-2003 | Micro F1 | 91.38, with a margin of 0.5 | 5 | 91.15 | Yes |

<sub>Each target is a published score, written down before the run.</sub>

Both runs pass. `use_cases/tab/README.md` and `use_cases/conll2003/README.md` hold each
seed's scores, the published ones and the baselines.

## Not built

The template leaves out, on purpose, the generation of training data, training on
datasets that label different classes, nested or overlapping spans, a search over training
settings, training on several GPUs, a screen for labelling by hand, and document context
for the tagger. The section "Not built" of `docs/SPEC.md` says where each would attach.

## Documents

| File | What it holds |
|---|---|
| `docs/SPEC.md` | How the pipeline works, with links to each area's file in `docs/spec/` |
| `docs/TECH_STACK.md` | The main technology choices |
| `docs/DECISIONS.md` | What was decided, and what was not built |
| `reference/runpod/` | The scripts that run the fits behind the published scores on a rented GPU. Not part of the pipeline |
| `docs/work/` | The work in progress |
| `AGENTS.md` | The instructions a coding agent follows in this repo |

## License

MIT. See `LICENSE`.
