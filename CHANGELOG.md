# Changelog

What changed in each version of the template, for someone who started from an earlier
one. Add an entry when a change is one a user of the template would notice.

A version is named by its date and is a git tag of the same name. A second version on
the same day adds a number, as in `2026-12-20.1`.

## Unreleased

## 2026-12-17.1

- The Python package is renamed from `token_classification` to `pii_detection`.
  Commands become `python -m pii_detection`. In a use case of your own, change the
  imports from `token_classification` in its reader, predictor or scorer, and the paths
  in its settings that start with `token_classification/`. Paths to the use case's own
  files, such as `reader.py:read_tab`, stay as they are.

## 2026-12-17

- The first version. Four commands prepare a use case's data, fit a predictor, predict
  and evaluate. The predictors are a fine-tuned transformer tagger, rules, Presidio,
  GLiNER, and a join of several. Two use cases, TAB and CoNLL-2003, each reproduce a
  published score.
