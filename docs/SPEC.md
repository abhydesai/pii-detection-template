# Spec

How the whole app works. Update it in the same change that alters how the app works.

## Keeping this file short

This file stays an overview that can be read in one sitting. When a section grows past
about a page, move its detail to `docs/spec/<area>.md` and leave here a short summary with
a link to that file. A reader starts here and opens only the area files the task needs.

## What each section holds

- "What the app does": what the app is, who it is for and what it does for them.
- "How it works": the main parts of the app and how they connect, with an architecture
  diagram of the app whose file is in `docs/images/`.
- "Areas": one entry per area, with a short summary and a link to its file in
  `docs/spec/` if it has one.

## What the app does

PII Detection Template is a Python pipeline that detects personal information (PII) in a
text and measures how well it does so. It takes a text and returns spans, each a start, an
end and a class, which is the PII type. It is for someone who has their own text and their
own PII types.

The pipeline's code holds nothing about a PII type or a dataset, so inside it is a general
pipeline for token classification. A use case is a folder that supplies its classes, its
datasets and how to read them. Someone who starts from this repo adds a folder for their
use case and prepares data, trains, predicts and scores with the same four commands,
without changing the pipeline's code.

The project is a template. It builds the least that works, puts each part that differs
between uses behind a swap point, and lists what it leaves out and where each would
attach. A swap point is a part with one built implementation that someone starting from
the template is likely to replace.

Two datasets show the pipeline correct. TAB, the Text Anonymization Benchmark, is the PII
use case: personal information in court cases. CoNLL-2003, a dataset of named entities, is
a check that the training code reproduces a published score.

## How it works

![The four commands and the files between them, the swap points, and the inside of the predictor](images/architecture.svg)

Everything passes between the parts as records. A record is an id, a text, an optional
question and optional spans. A predictor takes records and returns spans for each. What is
inside a predictor is its own business: a trained model, rules, or several predictors
joined.

Four commands run the pipeline. Each reads files and writes a run folder that holds a copy
of its settings and its results.

1. **Prepare** runs a use case's readers, which turn each dataset into records, checks
   every record and writes the splits.
2. **Fit** trains a predictor on the training records, with the development records for
   stopping and for thresholds, and writes a folder the predictor is loaded from.
3. **Predict** loads a predictor and writes its spans for a file of records, labelled or
   not.
4. **Evaluate** scores a file of predictions against labelled records with the use case's
   scorer.

The swap points are the reader, the predictor and the scorer. A use case's settings name
each by the file and function that holds it.

Fit needs a machine with a GPU for real training. Everything else runs on any machine, and
so does a trial of the fit command on a few records before each full run.

## Areas

- **The contract.** The record, the span, the predictor, fit, the files the commands read
  and write, and the run folder. [docs/spec/contract.md](spec/contract.md)
- **Use cases.** What a use case folder holds, its settings, readers and splits, and the
  two use cases built here. [docs/spec/use-cases.md](spec/use-cases.md)
- **Scoring.** The two general scorers, the totals, the intervals and the file of missed
  and wrong spans. [docs/spec/scoring.md](spec/scoring.md)
- **The tagger.** The predictor built here: an encoder with a tagging head, how spans
  become tags and back, windows for long texts, span scores, thresholds and the export for
  a CPU. [docs/spec/tagger.md](spec/tagger.md)
- **Rules and baselines.** The rules predictor, the function that joins two predictors,
  and the Presidio and GLiNER predictors. [docs/spec/rules-and-baselines.md](spec/rules-and-baselines.md)
- **Training runs.** Where each part runs, the trial before a full run, and where the
  scripts behind the published scores are. [docs/spec/training-runs.md](spec/training-runs.md)

## Not built

Each of these is left out on purpose. The line says where it would attach.

- **Generating training data,** by a language model or by labelling real text with one. It
  would be a step before Prepare that writes a dataset a reader then reads.
- **Training on datasets that label different classes.** A record would say which classes
  its dataset labels, the tagger's loss would leave the other classes open for that
  record, and both scorers would skip them.
- **Nested or overlapping spans, and a mention made of several pieces.** The record can
  hold overlapping spans, but the check in Prepare refuses them and the tagger cannot
  produce them. A use case would bring its own predictor and scorer.
- **A search over training settings.** It would call Fit and Evaluate in a loop.
- **Training on several GPUs.** It would change the tagger's training loop only.
- **A screen for labelling by hand.** It would write a dataset a reader then reads.
- **Document context for the tagger,** where a sentence is fed with its neighbours. It
  would change how the tagger builds its windows.
