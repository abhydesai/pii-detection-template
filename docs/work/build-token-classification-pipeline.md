# Build the token classification pipeline

Status: in progress

## What and why

Build the first version of the pipeline as `docs/SPEC.md` describes it: the contract, the
four commands, the two scorers, the tagger, the rules, the two baselines, and the two use
cases that show it correct, CoNLL-2003 and TAB.

## Spec

The behaviour is in `docs/SPEC.md` and the six files of `docs/spec/`. The tests below are
what the build has to pass. Every test runs on a CPU with the network blocked. A test that
needs a model builds a tiny one, with its tokenizer, from invented text.

| Area | Cases |
|---|---|
| Records | Each rule of `docs/spec/contract.md` refuses the record that breaks it, with the record's id. An unlabelled record and a labelled record with no spans stay distinct through a write and a read. Offsets hold on text with combining marks, joined emoji, characters outside the basic plane, CRLF line ends, a no-break space and right-to-left text. |
| Use cases | An unknown settings key is an error. A dataset label with no entry in the label map is an error. A split by group puts no group of the dataset, and no identical text, in two parts. The toy use case runs all four commands with no file under `token_classification/` naming it. |
| Commands | Each command writes a new run folder with its settings and `run.json`. Evaluate refuses predictions with a missing, an extra or a repeated id, and refuses an unlabelled record. Predict hands a predictor no labels. |
| Exact match | Counts on hand-made cases: a match, a wrong class, a wrong edge, a missed span, an extra span. The same counts as `seqeval` on random spans over invented words. A ratio with nothing under it is `null`. Micro and macro totals. |
| Character level | Counts on hand-made cases, and against a slow version that marks every character. Splitting one predicted span in two does not change the counts. |
| Intervals | The same seed gives the same interval. Records of one group are resampled together. |
| Spans to tags | Spans to tags and back returns the same spans, on tokenizers of three kinds built in the test. Two touching spans of one class stay two. Special tokens, padding and the question get no tag. A span that ends inside a word is counted and reported. |
| Windows | A text of any length is covered. Every text token gets one prediction. A span across every window edge is predicted whole, on made-up scores. A question that leaves too little room is an error. |
| Tags to spans | A stray `I-` tag starts a span. Whitespace at a span's ends is trimmed. A word is decided whole, for tokenizers of three kinds. A span's score is the mean of its words' probabilities. |
| Fit | A tiny model fits about twenty invented records to an F1 near 1, saves, loads and predicts the same spans. The same seed gives the same model. `--trial` runs fit, predict and evaluate on a few records. |
| Thresholds | The chosen threshold is the lowest of those with the best F1 on development. A class with no development span gets none. Loading applies them. |
| Export | The ONNX model gives the same spans as the original on the tiny model. A predictor from the exported folder runs with `torch` not installed. |
| Remote fit | Against the local provider: the pod is ended after a failure and after an interrupt; ending a missing pod is not an error; a copy that fails its hash stops the run; the key appears in no file. |
| Rules | A match that fails its validator is dropped. Of two overlapping matches the higher score is kept. Card, IBAN and phone cases, with look-alikes that must not match. |
| Join | Priority, then score, then length, then start. The result has no overlapping spans. |
| Baselines | Each adapter maps a stand-in model's output to spans and settles overlaps. Neither package is imported by the pipeline or its tests. |
| CoNLL-2003 | The reader on invented sentences in the dataset's file format, in both of its tag schemes. The words file gives back the original words. The pipeline's counts equal `seqeval`'s on the same predictions. |
| TAB | The reader on invented documents in the dataset's file format. The benchmark's measures on hand-made cases with known answers. |

## Plan

Each step writes its tests first, then the code that passes them. A stage ends with all
checks passing. A pull request has at most about 700 changed lines, with lock files and
data files not counted.

**Stage 0: finish starting the project**

- [x] 0.1 Create the Python project: `pyproject.toml` with the `dev` group, the
      `token_classification` package, `tests/`. The other dependency groups are each
      added in the step whose code first uses them. Set up the checks, the hooks and the CI
      workflow, with the network blocked in tests. Add the community files. See the
      `check` job pass once on GitHub. Delete the start instructions.

**Stage 1: records and use cases**

- [x] 1.1 `records.py`: `Span`, `Record`, `check_record`, `check_records`.
      `record_files.py`: the JSON Lines files. The record tests, with the awkward text.
- [x] 1.2 `use_case.py`: the settings dataclasses, `load_use_case`, and loading a function
      from a file and a name. The toy use case in `tests/use_cases/toy/`.
- [x] 1.3 The run folder and `run.json`. The Prepare command: the label map, the official
      split and the split by group, the download with its hash.

**Stage 2: predict and evaluate, end to end**

- [x] 2.1 `predictor.py`: the two protocols and the loader. A predictor in the tests that
      looks spans up in a dictionary. The Predict command.
- [x] 2.2 `scoring/metrics.py`: the counts and the totals. `scoring/exact_match.py` with
      the `seqeval` test. The Evaluate command with its id checks.
- [x] 2.3 `scoring/character_level.py`, the intervals by group, and `errors.jsonl`.
      Proof: the toy use case runs Prepare, Predict and Evaluate from the command line.

**Stage 3: the tagger**

- [x] 3.1 Spans to tags, the question pair, and the windows, with no model.
- [x] 3.2 Joining the windows' scores, tags to spans, and the span score, on made-up
      scores.
- [x] 3.3 Fit and load on a tiny model, the Fit command and `--trial`.
- [x] 3.4 Thresholds on the development records.
- [x] 3.5 The export to ONNX with the 8-bit file, the predictor on ONNX Runtime, and the
      timing command.

**Stage 4: CoNLL-2003**

- [x] 4.1 `remote/provider.py`, the local provider, `remote_fit` and its table of seeds.
      Then `remote/runpod.py`.
- [x] 4.2 The CoNLL-2003 use case: its reader with the words file, the comparison with
      `seqeval`, its settings, and its `README.md` with the target and the margin.
- [x] 4.2.1 The remote fit, the provider interface and the RunPod provider leave the
      package, with their tests, for `reference/runpod/`.
- [x] 4.2.2 The tagger decides per word: `words.py`, the spans from the mean of a word's
      tokens, and the count of labels that end inside a word.
- [x] 4.3 The run. The trial on the developer's machine, then five seeds on a rented GPU
      with `reference/runpod/`, on the developer's go. Then the export of one seed's
      model, its 8-bit score and the CPU timings. The results go into the use case's
      `README.md`.

**Stage 5: rules, the join and the baselines**

- [x] 5.1 The rules predictor and its three validators.
- [x] 5.2 `join_predictors.py`.
- [x] 5.3 The Presidio predictor, then the GLiNER predictor.

**Stage 6: TAB**

- [x] 6.1 The TAB use case: its reader with the annotations file and its settings. Then
      its scorer with the benchmark's measures, and its `README.md` with the target copied
      from the paper. The pull requests change nothing under `token_classification/`.
- [ ] 6.2 The run. The trial, then the training on a rented GPU with
      `reference/runpod/`, on the developer's go.
      Presidio and GLiNER are scored on the same test records. The results go into the
      use case's `README.md`.

**Stage 7: finish**

- [ ] 7.1 `README.md`: what the template does, how to add a use case, the four commands,
      the two results, and what is not built. `CHANGELOG.md` and the first version.

### Pull requests per step

| Step | Pull requests | What each holds |
|---|---|---|
| 0.1 | 1 | The project, the checks, CI and the community files |
| 1.1 | 1 | Records and their files |
| 1.2 | 1 | Settings, loading and the toy use case |
| 1.3 | 2 | The run folder with the label map and the splits; then the download and the Prepare command |
| 2.1 | 1 | The protocols, the loader and Predict |
| 2.2 | 1 | The metrics, exact match and Evaluate |
| 2.3 | 1 | Character level, intervals and the errors file |
| 3.1 | 1 | Spans to tags, the question and windows |
| 3.2 | 1 | The join of windows, tags to spans and the span score |
| 3.3 | 2 | Fit, save and load; then the Fit command and the trial |
| 3.4 | 1 | Thresholds |
| 3.5 | 2 | The export and the ONNX predictor; then the timing command |
| 4.1 | 2 | The provider interface, the local provider and `remote_fit`; then the RunPod provider |
| 4.2 | 1 | The CoNLL-2003 use case |
| 4.2.1 | 1 | The move of the RunPod scripts out of the package |
| 4.2.2 | 1 | The tagger decides per word |
| 4.3 | 1 | The results of the run |
| 5.1 | 1 | The rules predictor |
| 5.2 | 1 | The join |
| 5.3 | 2 | Presidio; then GLiNER |
| 6.1 | 2 | The reader and settings; then the scorer and the target |
| 6.2 | 4 | The target without a margin and the scorer's fixes; then Presidio and GLiNER on TAB; then a rented fit that goes on when the connection breaks; then the results of the run |
| 7.1 | 1 | The README, the changelog and the version |

### Steps that wait on the developer

Steps 4.3 and 6.2 each start a paid run on a rented GPU. Before either, the build stops
and asks, naming the card, the time limit and the expected cost. Nothing else in the plan
costs money beyond the reviews.

## Answers to the start questions

- The project's name in a title is "PII Detection Template". It is a command-line
  tool and a package.
- The repo is public, under the MIT license, at `abhydesai/pii-detection-template`,
  and is marked as a template.
- It is released in versions named by date, such as `2026-12-20`, with `.1`, `.2` for
  later ones on the same day. The first version is cut when the whole plan is built.
- Checks: the Python half of the defaults in `docs/agents/CHECKS.md`, run through
  `npm run check`.
- Community files: all five, which are the code of conduct, the contributing guide, the
  security policy, the issue forms and the pull request template.
- A change reaches `main` through a pull request, reviewed by `ai-code-review` before the
  merge.
- It holds one key, for RunPod, read from the environment and named in `.env.example`. It
  calls one paid service, RunPod. It handles no personal data of its own: the two datasets
  are public, and neither is committed.
- It runs on the developer's machine, with training on a rented GPU.

## Open questions

None.

## Notes for the next session

Stages 0 to 5 and step 6.1 are done. In step 6.2 the first two pull requests are the
target and the baselines. The first rented run failed when the ssh connection broke, so
the third pull request makes a rented fit go on through a broken connection, and the run
follows it.

Left for the developer, since `SECURITY.md` and the issue forms depend on it: watch the
repo with "Security alerts" ticked, and check that "Insights", "Community standards" ticks each
community file.
