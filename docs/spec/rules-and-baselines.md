# Rules and baselines

Three more predictors behind the contract in [contract.md](contract.md), and the function
that joins two predictors into one. None of them has a fit.

## The rules predictor

In `token_classification/rules/`. A rule finds a structured identifier by its form.

```yaml
predictor:
  load: token_classification/rules/predictor.py:load
  settings:
    rules:
      - name: card_number
        label: CARD
        pattern: '\b[2-6](?:[ -]?\d){12,18}\b'
        validator: luhn            # optional: a named check on the matched text
        score: 0.9                 # the score its spans carry
      - name: iban
        label: IBAN
        pattern: '\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b'
        validator: iban
        score: 1.0
      - name: phone
        label: PHONE
        pattern: '(?<![\w+])\+?\(?\d(?:[ .()-]{0,2}\d){6,14}\b'
        validator: phone
        region: GB                 # optional: the country of a number without a `+`
        score: 0.6
```

- A rule is a regular expression, the class its matches get, an optional validator and the
  score its spans carry.
- A validator is a named function that takes the matched text and says whether it is well
  formed. Built: `luhn` for card numbers, `iban` through `python-stdnum`, and `phone`
  through `phonenumbers`. A match that fails its validator is dropped.
- A pattern can take in digits that follow a number, as in `4111 1111 1111 1111 12/27`. So
  when a match fails, its shorter ends are tried, the longest first, and then the search
  goes on from the next word. These other ends and starts are never inside a run of
  letters and digits. Where the first match starts and ends is up to the pattern, so let
  it start and end between words. `\b` does that, except before a `+` or a bracket, where
  the pattern above for phone numbers has `(?<![\w+])`.
- `phone` checks a number that starts with `+` and its country's code. A number written
  without them needs the rule's `region`, and is dropped when the rule has none. For
  several countries, write a rule for each.
- A validator shows that a value is well formed, not that it is what the class says: one
  random string of digits in ten passes the card check. A rule's score says how far to
  trust it.
- Where two rules match overlapping characters, the span with the higher score is kept,
  then the longer one, then the earlier start.
- The validators' two libraries are in the dependency group `rules`.

## Joining two predictors

`token_classification/join_predictors.py` makes one predictor of several.

```yaml
predictor:
  load: token_classification/join_predictors.py:load
  settings:
    parts:
      - {name: rules,  priority: 2, load: ..., settings: {...}}
      - {name: tagger, priority: 1, load: ..., settings: {...}, fit_run: ...}
```

- A part's `load` and `fit_run` are paths from the repo's root. A part with no fit leaves
  `fit_run` out. Predict takes no `--fit-run` for a join.
- A part can name the `classes` it finds, when they are only some of the use case's. A
  tagger needs them here when it was fitted without a class that the rules add.
- Each part predicts on its own. Where spans of two parts overlap, the span of the part
  with the higher priority is kept. Within one priority the higher score wins, then the
  longer span, then the earlier start. A span with no score comes after those with one.
- The result follows the contract: no two spans overlap.
- The same function, `join`, settles overlapping spans inside one predictor's output,
  which Presidio and GLiNER both produce.

## Presidio

In `token_classification/baselines/presidio.py`. It runs Microsoft Presidio's analyzer
and returns its results as spans.

```yaml
predictor:
  load: token_classification/baselines/presidio.py:load
  settings:
    recognizers: [SpacyRecognizer, EmailRecognizer, PhoneRecognizer]
    model: use_cases/<name>/data/en_core_web_sm-3.8.0   # a folder, from the repo's root
    language: en                                        # optional, and `en` without it
    entities: {PERSON: PERSON, EMAIL_ADDRESS: EMAIL, PHONE_NUMBER: PHONE}
```

- `recognizers` holds the class names of Presidio's own recognizers. `SpacyRecognizer`
  returns what the language model finds, and the others find a form, as a rule does. Those
  that download a model of their own or call a service are refused.
- `entities` gives the class of each of Presidio's entity types. A type with no entry is
  dropped. One that none of the recognizers finds is refused.
- A span's score is the one Presidio gives it.
- `model` is the folder of a spaCy model, the one that holds its `config.cfg`. It is in
  the `.whl` file of the model's release, which is a zip file, at
  `https://github.com/explosion/spacy-models/releases`.
- Nothing is downloaded at prediction. The recognizer of e-mail addresses would download a
  list of internet domains, so the one that comes with its package is used.
- Run Predict with the group: `uv run --group presidio python -m token_classification
  predict ...`.

## GLiNER

In `token_classification/baselines/gliner.py`. It runs a GLiNER checkpoint with no
training, asking it for the use case's classes.

```yaml
predictor:
  load: token_classification/baselines/gliner.py:load
  settings:
    checkpoint: urchade/gliner_small-v2.1
    revision: 4e091416cf7c3481db542c2a3d26156916f3a47f
    descriptions: {PERSON: [person], PLACE: [city, country]}
    lowest_score: 0.5                    # optional, and 0.5 without it
```

- `descriptions` holds the words that ask the model for each class, one entry or several.
  Every class needs at least one, and no two entries can be the same.
- `lowest_score` is the lowest score a span must have, at least 0 and below 1. A span's
  score is the model's.
- A text longer than the checkpoint's input is cut into pieces at whitespace, and the
  pieces' spans are joined. The checkpoint's settings give its input's length in words. A
  span that lies across a cut is not found whole.
- The checkpoint is downloaded from the Hugging Face Hub when it is first used. One that
  comes without a tokenizer and its encoder's settings, as the one above, takes them from
  the encoder it was made from, at that encoder's latest revision.
- It runs on the CPU.
- `gliner` needs an earlier `transformers` than the group `train`, so it is installed
  without the default group: `uv run --no-dev --group gliner python -m
  token_classification predict ...`.

## How baselines are scored

A baseline is scored by the same scorers on the same test records as the tagger. Its
settings are a use case folder of their own, such as `use_cases/tab_presidio/`, which
names the dataset and the scorer of the use case it is compared in. It is not prepared
itself: it predicts on that use case's prepared test records. Presidio,
GLiNER and their models are in optional dependency groups, so the pipeline and its tests
install neither. For the same reason, `typings/` declares the types of the parts of these
packages that are used. A change that uses another part adds it there.
