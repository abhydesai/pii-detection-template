"""Trains the tagger and writes the folder it is loaded from."""

import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainingArguments,
    set_seed,
)

from token_classification.predict import predict_spans
from token_classification.records import InvalidRecord, Record
from token_classification.scoring.exact_match import count
from token_classification.scoring.metrics import Counts
from token_classification.tagger.batches import make_batch, pad
from token_classification.tagger.predictor import Tagger
from token_classification.tagger.scores_to_spans import (
    join_window_scores,
    scores_to_spans,
)
from token_classification.tagger.settings import TaggerSettings, read_tagger_settings
from token_classification.tagger.span_tags import tag_names, tag_tokens
from token_classification.tagger.thresholds import Threshold, choose_thresholds
from token_classification.tagger.torch_model import load_torch_model, takes_type_ids
from token_classification.tagger.windows import EncodedRecord, RecordEncoder, Window
from token_classification.use_case import InvalidSettings

_NOT_IN_THE_LOSS = -100  # the label `torch` leaves out


@dataclass(frozen=True)
class _Example:
    """A window with the tag of each of its positions."""

    window: Window
    labels: list[int]


def fit(
    train: Sequence[Record],
    development: Sequence[Record],
    settings: Mapping[str, Any],
    classes: Sequence[str],
    folder: Path,
) -> list[float]:
    """Train on the records, keep the best epoch on development, and write the folder.

    It returns the mean training loss of each epoch.

    This refuses records it cannot learn from, a window the encoder has no room for and a
    training whose loss is no finite number, which writes no predictor.
    What else can be wrong with a checkpoint is left to `transformers` to say.
    """
    chosen = read_tagger_settings(settings)
    _check_records(train, "training")
    _check_records(development, "development")
    tags = tag_names(classes)
    tokenizer: Any = AutoTokenizer.from_pretrained(
        chosen.encoder, revision=chosen.revision
    )
    if not tokenizer.is_fast:
        raise InvalidSettings(f"{chosen.encoder} has no fast tokenizer")
    config = AutoConfig.from_pretrained(chosen.encoder, revision=chosen.revision)
    longest = getattr(config, "max_position_embeddings", None)
    _check_window(chosen, min(tokenizer.model_max_length, longest or math.inf))
    encoder = RecordEncoder(
        tokenizer.backend_tokenizer, chosen.window_tokens, chosen.overlap_tokens
    )
    examples, lost = _make_examples(train, encoder, tags)
    # A batch without one tag has no loss, as of a blank text, which has no tokens.
    examples = [each for each in examples if set(each.labels) - {_NOT_IN_THE_LOSS}]
    if not examples:
        raise InvalidSettings("the training records have no text to learn from")
    encoded = [encoder.encode(record) for record in development]
    set_seed(chosen.seed)  # the tagging head starts from random weights
    model = AutoModelForTokenClassification.from_pretrained(
        chosen.encoder,
        revision=chosen.revision,
        dtype=torch.float32,
        id2label=dict(enumerate(tags)),
        label2id={tag: index for index, tag in enumerate(tags)},
    )
    with_type_ids = takes_type_ids(model)

    def collate(batch: Sequence[_Example]) -> dict[str, torch.Tensor]:
        arrays = make_batch([example.window for example in batch], with_type_ids)
        arrays["labels"] = pad([example.labels for example in batch], _NOT_IN_THE_LOSS)
        return {name: torch.from_numpy(array) for name, array in arrays.items()}

    def score(prediction: EvalPrediction) -> dict[str, float]:
        return {
            "f1": _micro_f1(
                development, encoded, np.asarray(prediction.predictions), tags
            )
        }

    with tempfile.TemporaryDirectory() as checkpoints:
        trainer = Trainer(
            model=model,
            args=_training_arguments(chosen, checkpoints),
            train_dataset=examples,
            eval_dataset=_make_examples(development, encoder, tags)[0],
            data_collator=collate,
            compute_metrics=score,
        )
        trainer.train()
        epochs = _epochs(trainer.state.log_history)
        _check_losses([epoch["loss"] for epoch in epochs])
        # Read as any checkpoint is. The trainer's own `load_best_model_at_end` leaves out
        # the weights that `bert-base-cased` and others have under old names.
        best = AutoModelForTokenClassification.from_pretrained(
            trainer.state.best_model_checkpoint, dtype=torch.float32
        )
        best.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    thresholds: dict[str, Threshold] = {}
    if chosen.thresholds:
        # Predicted as a load does it, so a threshold is set on the scores it is used on.
        tagger = Tagger(
            load_torch_model(folder), tokenizer.backend_tokenizer, chosen, classes
        )
        predicted = predict_spans(tagger, development, classes)
        thresholds = choose_thresholds(development, predicted, classes)
    spans = sum(len(record.spans or ()) for record in train)
    fitted = {
        "classes": list(classes),
        "settings": asdict(chosen),
        "epochs": epochs,
        "thresholds": {label: asdict(each) for label, each in thresholds.items()},
        "train_spans": spans,
        "share_of_spans_the_tags_cannot_give_back": lost / spans if spans else None,
    }
    text = json.dumps(fitted, indent=2) + "\n"
    (folder / "tagger.json").write_text(text, "utf-8")
    return [epoch["loss"] for epoch in epochs]


def _check_records(records: Sequence[Record], part: str) -> None:
    if not records:
        raise InvalidSettings(f"the tagger needs {part} records, and there are none")
    for record in records:
        if record.spans is None:
            raise InvalidRecord(record.id, f"a {part} record must be labelled")


def _check_window(settings: TaggerSettings, longest: float) -> None:
    if settings.window_tokens > longest:
        raise InvalidSettings(
            f"window_tokens is {settings.window_tokens}, and {settings.encoder} takes "
            f"{longest}"
        )


def _check_losses(losses: Sequence[float]) -> None:
    for number, loss in enumerate(losses, start=1):
        if not math.isfinite(loss):
            raise InvalidSettings(
                f"the loss of epoch {number} is {loss}; try a lower learning_rate"
            )


def _make_examples(
    records: Sequence[Record], encoder: RecordEncoder, tags: Sequence[str]
) -> tuple[list[_Example], int]:
    """Return the records' windows with their labels, and the spans the tags lose."""
    examples = []
    lost = 0
    number = {tag: index for index, tag in enumerate(tags)}
    for record in records:
        encoded = encoder.encode(record)
        tagged, lost_here = tag_tokens(record.text, record.spans or (), encoded.offsets)
        lost += lost_here
        for window in encoded.windows:
            labels = [_NOT_IN_THE_LOSS] * len(window.input_ids)
            counted = tagged[window.counted.start : window.counted.stop]
            labels[window.counted_positions] = [number[tag] for tag in counted]
            examples.append(_Example(window, labels))
    return examples, lost


def _training_arguments(settings: TaggerSettings, checkpoints: str) -> TrainingArguments:
    return TrainingArguments(
        output_dir=checkpoints,
        num_train_epochs=settings.epochs,
        learning_rate=settings.learning_rate,
        per_device_train_batch_size=settings.batch_size,
        per_device_eval_batch_size=settings.batch_size,
        seed=settings.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        logging_nan_inf_filter=False,  # else a loss that is no number is logged as 0
        metric_for_best_model="f1",  # `fit` loads the checkpoint of the best epoch
        greater_is_better=True,
        save_total_limit=1,
        remove_unused_columns=False,  # the examples have no columns
        report_to="none",
        dataloader_pin_memory=torch.cuda.is_available(),
    )


def _micro_f1(
    records: Sequence[Record],
    encoded: Sequence[EncodedRecord],
    scores: np.ndarray,
    tags: Sequence[str],
) -> float:
    """Return the F1 over all classes under exact match, 0 when there is none."""
    rows = iter(scores)
    total = Counts()
    for record, each in zip(records, encoded, strict=True):
        joined = join_window_scores(each, [next(rows) for _ in each.windows])
        found = scores_to_spans(record.text, each.offsets, joined, tags)
        total = sum(count(record.spans or (), found).values(), total)
    return total.ratios()["f1"] or 0.0


def _epochs(history: Sequence[Mapping[str, float]]) -> list[dict[str, float]]:
    """Return the mean loss and the development F1 of each epoch."""
    losses = [entry["loss"] for entry in history if "loss" in entry]
    scores = [entry["eval_f1"] for entry in history if "eval_f1" in entry]
    return [
        {"loss": loss, "development_f1": f1}
        for loss, f1 in zip(losses, scores, strict=True)
    ]
