# The tagger

The predictor this repo builds, in `token_classification/tagger/`. It is an encoder from
Hugging Face `transformers` with a tagging head. Everything on this page is inside the
predictor. None of it is part of the contract.

## Settings

```yaml
predictor:
  fit: token_classification/tagger/fit.py:fit
  load: token_classification/tagger/predictor.py:load
  settings:
    encoder: bert-base-cased      # any checkpoint with a tokenizer.json
    revision: "..."               # the checkpoint's pinned revision
    window_tokens: 512            # the longest input, special tokens included
    overlap_tokens: 128           # text tokens two neighbouring windows share, 1 or more
    epochs: 4
    learning_rate: 3.0e-5
    batch_size: 16
    seed: 1
    thresholds: false             # true sets a threshold per class on development
```

## From spans to tags

The tags are BIO: `O`, and `B-` and `I-` for each class.

- The tokenizer's offsets give each token its characters in the text. Tags are built from
  the record's spans and these offsets only, never by pairing two lists by position.
- A token whose characters overlap a span gets that span's class. The first such token of
  a span gets `B-` and the rest `I-`, so two touching spans of one class stay two spans.
- Special tokens, padding and the question's tokens get no tag and are left out of the
  loss.
- A token that overlaps two spans gets the class of the first.
- A span is lost when its tags do not give back its edges by the rules of "From tags to
  spans" below. One that starts or ends inside a word is lost, and so is one that ends on
  whitespace or on a character the tokenizer leaves out. The tagger counts such spans and
  writes their share of all spans into the fit run. Exact match cannot find them.

## The question

When the use case has a question, each window's input is the pair of the question and a
stretch of the text. The question's tokens are taken from the window's length first. A
question that leaves fewer text tokens than twice the overlap is an error, with the
record's id.

## Windows

A text longer than one window is cut into windows over its text tokens, each sharing
`overlap_tokens` with the next. A text of any length is covered, and nothing is cut off
silently.

- **In training** each window is one example. A token that sits in two windows is counted
  in the loss in one of them, the window where it is furthest from an edge.
- **In prediction** the windows' scores are joined before any decoding: each text token
  takes its scores from the window where it is furthest from an edge. The record then has
  one row of scores per text token, and the tags are decoded once for the whole record.
- An edge is where a window cuts the text, so the start and the end of the text are none.
  Of the tokens two windows share, the first half counts in the earlier window and the
  second half in the later one.

A span across the edge of a window is therefore predicted whole.

## From tags to spans

- Each word is decided whole, so a span never holds a part of one. A word is a run of
  letters and digits with their marks, and any other character is a word of its own. The
  characters that join letters without being shown, such as the soft hyphen and the
  zero-width joiner, stay inside the word. The zero-width space ends one. This is read
  from the text and is the same for every tokenizer. A token that starts in the
  word the token before ends in goes with it. In a script written without spaces, such as
  Chinese, Japanese or Thai, every token is decided alone.
- A word's probabilities are the mean of its tokens'. Its class is the one with the
  highest probability, `B-` and `I-` together, or none when `O` has at least as much.
- A word continues the span before it when that span ends at the word before, has the same
  class, and the word's first token has `I-` at least as probable as `B-`. Otherwise it
  starts a new span. A token of whitespace alone is no word, so it ends no span.
- A span runs from its first token's first character to its last token's last character.
  Whitespace at either end of the span is trimmed, since some tokenizers count the space
  before a word as part of the token. The marks on the last character that are characters
  of their own, such as an accent or a vowel sign, are taken in, since some tokenizers
  leave them out.
- Some tokenizers give two tokens characters that overlap. A span leaves out the
  characters an earlier span holds, so two spans never overlap.
- A span's score is the mean, over its words, of the probability of the span's class,
  which is that of `B-` and `I-` together. A word that an earlier span holds is left out
  of the mean. The score ranks spans. It is not a calibrated
  probability.

## Thresholds

With `thresholds: true`, fit ends by predicting the development records and choosing, for
each class, the lowest score a span of that class must have. The choice is the value that
gives the highest F1 of that class under exact match on the development records, and the
lowest such value on a tie. The values tried are 0, which keeps every span, and the middle
between each two neighbouring scores. The thresholds are written into the predictor's
folder with each class's development F1, with and without its threshold, and loading
applies them. A class with no label span in the development records gets no threshold.

## Training

- The loop is `transformers`' `Trainer`. The model is the checkpoint's
  `AutoModelForTokenClassification`.
- The development records choose the epoch that is kept, by micro F1 under exact match.
- Fit writes into the predictor's folder the model, the tokenizer and `tagger.json`, which
  holds the classes, the settings, the thresholds, the loss and the development F1 of each
  epoch, and the share of the training spans the tags cannot give back.
- A training record with no tokens, such as a blank text, is left out of the training.
- A fit whose loss is no finite number in an epoch fails and writes no predictor.
- A load uses the settings the fit wrote, and refuses a use case with other classes.
- The same seed gives the same model on the same machine when it trains on a CPU. On a GPU
  two runs of one seed can differ slightly.

## The export for a CPU

`uv run python -m token_classification.tagger.export --use-case <folder>
--fit-run <run folder> --records <file>` writes the model as an ONNX file, and a second
file quantized to 8 bits. Its run folder, under `runs/export/`, holds a predictor folder
for each, `full/predictor/` and `8-bit/predictor/`. Predict takes `full/` or `8-bit/` as its
`--fit-run`. Such a predictor runs on ONNX Runtime and needs neither `torch` nor a network.

- The records are the development records of the prepare run. The export checks that the
  full ONNX model gives the same spans on them as the original, and fails when it does
  not.
- `export.json` holds the micro F1 under exact match of the full and the 8-bit file on
  those records. They are measured on the machine that exports, and the 8-bit file can
  score differently on another kind of processor.

`uv run python -m token_classification.tagger.timing --use-case <folder>
--fit-run <full/ or 8-bit/> --records <file> --threads <number>` times an exported
predictor on a CPU, from text in to spans out.

- Each record is predicted alone, after a warm-up on the file's first 20 records that is
  not timed. The number of threads is 1 when it is not given.
- `timing.json`, in a run folder under `runs/timing/`, holds the number of threads and the
  median and the 95th percentile in milliseconds per record. They are given by length of
  text: up to 100, 1,000 and 10,000 characters, and over that. Each group has its number
  of records, and one with none is left out.
- The times are those of the machine that ran the command.
