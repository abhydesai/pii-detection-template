# Changelog

What changed in each version of the template, for someone who started from an earlier
one. Add an entry when a change is one a user of the template would notice.

A version is named by its date and is a git tag of the same name. A second version on
the same day adds a number, as in `2026-12-20.1`.

## Unreleased

- The Python package is renamed from `token_classification` to `pii_detection`.
  Commands become `python -m pii_detection`, and the paths in a use case's settings
  start with `pii_detection/`.

## 2026-12-17

- The first version. Four commands prepare a use case's data, fit a predictor, predict
  and evaluate. The predictors are a fine-tuned transformer tagger, rules, Presidio,
  GLiNER, and a join of several. Two use cases, TAB and CoNLL-2003, each reproduce a
  published score.
