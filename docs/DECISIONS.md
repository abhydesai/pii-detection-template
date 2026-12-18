# Decisions

A dated log of decisions about this repo: what was chosen, and what was turned down or not
built.

## Keeping this log

- Add an entry when the user decides for or against something that someone might later
  question or redo, for example a feature that was considered and not built. Leave out
  routine implementation detail.
- Add new entries at the end. Don't edit old entries. To reverse a decision, add a new
  entry that names the one it replaces.
- Before proposing a new approach or feature, search this file for an earlier decision on
  it.
- When this file gets long, move the older entries to `docs/decisions/` and link to them
  from here.

## Entry format

```markdown
### YYYY-MM-DD: the decision in one sentence

- Why: the reason, in a sentence or two.
- Rejected or not built: what was turned down, and why.
```

## Log

### 2026-12-16: the output of every use case is spans, each a start, an end and a class

- Why: this covers every token classification formulation. The class is whatever the use
  case says it is, such as an entity type or a level of relevance.
- Rejected or not built: a separate stage that adds a second label to a span.

### 2026-12-16: a question is an optional input, set per use case

- Why: some uses tag a text in the light of a question about it. Within one use case every
  record has a question or none does, so a predictor always sees input of one shape.
- Rejected or not built: a question on some records of a use case and not on others.

### 2026-12-16: the contract is a predictor of text in and spans out, and is not tied to a transformer

- Why: a predictor can be a trained model, rules, heuristics or a mix. The transformer
  tagger is the one built here, and its tokens, tags, windows and thresholds stay inside
  it.
- Rejected or not built: stages or record fields that only a tagger needs.

### 2026-12-16: a record is labelled or not; predict runs on both, fit and evaluate need labels

- Why: prediction is run on new text with no labels, and scoring needs them.

### 2026-12-16: generating training data is not part of the pipeline

- Why: a token classification problem normally comes with training data. A use case with
  none makes its data outside the pipeline, and a reader then reads it.
- Rejected or not built: stages that write documents with a language model or label real
  text with one.

### 2026-12-16: the pipeline's scorers are general, and a use case with a custom score brings its own

- Why: exact match and character level suit any use case. A score defined by one
  benchmark or competition belongs to that use case.

### 2026-12-16: fit takes training and development records, a record has a group, and a predicted span can have a score

- Why: a review of the draft specs showed that any predictor that learns needs development
  records to stop and to set thresholds, that records sharing a text must stay on one side
  of a split, and that rules and baselines return scores too.

### 2026-12-16: training on datasets that label different classes is not built

- Why: neither use case of the first build mixes datasets, so nothing would exercise it.
  `docs/SPEC.md` says where it would attach.

### 2026-12-16: the second use case is TAB, the Text Anonymization Benchmark

- Why: it is open under the MIT licence, real text with character offsets and long
  documents, and has a peer-reviewed published score.
- Rejected or not built: a Kaggle PII dataset, whose test set is hidden, and a Spanish
  clinical dataset, which would change the encoder.

### 2026-12-16: real training runs on a rented GPU; everything else runs on the developer's machine

- Why: an encoder is not trained on a CPU. Before each paid run the same fit command is
  tried on the developer's machine on a few records, so a fault costs nothing.

### 2026-12-16: the CoNLL-2003 target is 91.38 micro F1, and the mean of five seeds must be within 0.5

- Why: 91.38 is the mean of five runs of plain fine-tuning of BERT-base in a 2023 study
  (arXiv 2212.09747), which is the setup this tagger has.
- Rejected or not built: the BERT paper's 92.4, which fed document context to the model.

### 2026-12-16: the repo has all five community files of agent-repo-template 2026-12-13

- Why: the repo is public. They are the code of conduct, the contributing guide, the
  security policy, the issue forms and the pull request template.
- Rejected or not built: none was declined.

### 2026-12-17: the template is for PII detection, and the pipeline inside stays general

- Why: good models already exist for named entities and part-of-speech tagging, and PII
  needs steps after detection that a general template would not have. The pipeline's code
  still holds nothing about a PII type.
- The project is named PII Detection Template. CoNLL-2003 stays as a check that the
  training code reproduces a published score, and TAB is the PII use case.
- Rejected or not built: renaming the Python package `token_classification`.

### 2026-12-17: the scripts for a rented GPU are outside the package, in `reference/runpod/`

- Why: someone who starts from the template is not expected to rent a GPU the way this
  project does, so the pipeline holds no vendor. Fit runs on any machine with a GPU.
- The scripts and their tests stay in the repo, since an update of the template runs them
  again for the published scores. The card and the hours are options of the script and no
  longer in a use case's settings.
- This narrows the entry of 2026-12-16 on real training runs: it is how this project makes
  its published scores, not a part of the template.
- Rejected or not built: a remote fit command in the package.

### 2026-12-17: the tagger decides per word, not per token

- Why: deciding per token can give a part of a word, such as `AN` in `ROMANIA`. On the
  CoNLL-2003 development set, deciding per word raised micro F1 in both fits that were
  compared. `docs/spec/tagger.md` says what a word is.
- A label that starts or ends inside a word can then not be predicted. The fit counts such
  labels in the share of spans it reports as lost.
- Rejected or not built: the tokenizer's own words. Those of some tokenizers hold the
  punctuation next to a word, so a name before a comma could not be found.

### 2026-12-17: the TAB target is a mean token F1 of 0.876 over three seeds, with no margin

- Why: 0.876 is worked out from the recall and the precision of the paper's fine-tuned
  Longformer on the test set. The paper weights its loss towards recall and this tagger
  does not. On the development set the paper's F1 without the weight is 0.891, against
  0.859 with it, so a run that reproduces the paper is expected above the target.
- Rejected or not built: a margin of 0.020, with which a mean of 0.856 would have passed.

### 2026-12-17: a rented fit does not depend on a connection that holds for hours

- Why: the first TAB run on a rented GPU failed after 9 minutes because the ssh connection
  to the pod broke, and the fit ran inside that connection.
- Each long command on the pod now runs in the background there, with its output in a
  file. The script looks at it with short connections and connects again after a break,
  until the pod's time limit. A broken connection alone does not end the pod, which still
  ends itself at that limit. A real failure of a command, or a stop by the user, ends it.
- Rejected or not built: any other change to the scripts.

### 2026-12-17: the Python package is renamed `pii_detection`

- Replaces the part of "the template is for PII detection, and the pipeline inside stays
  general" that kept the package's name.
- Why: the repo is `pii-detection-template`, and the names an adopter types, such as
  `python -m pii_detection` and the paths in a use case's settings, should match it.
- In earlier entries, `token_classification` is the package now named `pii_detection`.
- Rejected or not built: none was declined.

### 2026-12-18: one architecture diagram, shown in the README and the spec

- Why: someone starting from the template should understand the diagram from the diagram
  alone, without going between the README and the spec.
- The diagram names the files the commands pass on and shows the inside of the predictor,
  with a join of the rules and the tagger as the example.
- Rejected or not built: a second diagram for the predictor, shown in the spec only.
