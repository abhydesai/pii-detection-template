"""The tagger as a predictor: an encoder that was fitted with a tagging head."""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from token_classification.records import Record, Span
from token_classification.tagger.scores_to_spans import (
    join_window_scores,
    scores_to_spans,
)
from token_classification.tagger.settings import TaggerSettings, read_tagger_settings
from token_classification.tagger.span_tags import tag_names
from token_classification.tagger.thresholds import Threshold, keep_above
from token_classification.tagger.windows import RecordEncoder, Window
from token_classification.use_case import InvalidSettings

# Returns the scores of some windows: a row per position and a column per tag for each.
type ScoreWindows = Callable[[Sequence[Window]], Sequence[np.ndarray]]

ONNX_FILE = "model.onnx"  # in the predictor folder of an exported tagger


class Tagger:
    """Finds the spans of records with a fitted encoder."""

    def __init__(
        self,
        score_windows: ScoreWindows,
        tokenizer: Tokenizer,
        settings: TaggerSettings,
        classes: Sequence[str],
        thresholds: Mapping[str, Threshold] | None = None,
    ) -> None:
        self._score_windows = score_windows
        self._encoder = RecordEncoder(
            tokenizer, settings.window_tokens, settings.overlap_tokens
        )
        self._batch_size = settings.batch_size
        self._tags = tag_names(classes)
        self._thresholds = thresholds or {}

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the spans of each record, in the records' order."""
        encoded = [self._encoder.encode(record) for record in records]
        scores = iter(self._score([w for each in encoded for w in each.windows]))
        spans = []
        for record, each in zip(records, encoded, strict=True):
            joined = join_window_scores(each, [next(scores) for _ in each.windows])
            found = scores_to_spans(record.text, each.offsets, joined, self._tags)
            spans.append(keep_above(found, self._thresholds))
        return spans

    def _score(self, windows: Sequence[Window]) -> list[np.ndarray]:
        """Score windows of about one length together, which needs the least padding."""
        by_length = sorted(
            range(len(windows)), key=lambda index: len(windows[index].input_ids)
        )
        scores: dict[int, np.ndarray] = {}
        for first in range(0, len(windows), self._batch_size):
            batch = by_length[first : first + self._batch_size]
            found = self._score_windows([windows[index] for index in batch])
            scores.update(zip(batch, found, strict=True))
        return [scores[index] for index in range(len(windows))]


def load(
    folder: Path | None, settings: Mapping[str, Any], classes: Sequence[str]
) -> Tagger:
    """Return the tagger a fit wrote into the folder, with the settings of that fit.

    This refuses no folder, and a fit on other classes. It does not check that the files
    in the folder are whole.
    """
    if folder is None:
        raise InvalidSettings(
            "the tagger needs a fit; give its run folder as --fit-run, "
            "or as fit_run when it is a part of a join"
        )
    check_classes(folder, classes)
    # Imported here, so that an exported tagger does not need `torch`.
    if (folder / ONNX_FILE).is_file():
        from token_classification.tagger.onnx_model import load_onnx_model

        return build_tagger(folder, load_onnx_model(folder))
    from token_classification.tagger.torch_model import load_torch_model

    return build_tagger(folder, load_torch_model(folder))


def check_classes(folder: Path, classes: Sequence[str]) -> None:
    """Refuse a folder whose tagger was fitted on other classes."""
    fitted = json.loads((folder / "tagger.json").read_text("utf-8"))
    if fitted["classes"] != list(classes):
        raise InvalidSettings(
            f"{folder} was fitted on the classes {', '.join(fitted['classes'])}, "
            f"not {', '.join(classes)}"
        )


def build_tagger(folder: Path, score_windows: ScoreWindows) -> Tagger:
    """Return the tagger of the folder, with its model already loaded."""
    fitted = json.loads((folder / "tagger.json").read_text("utf-8"))
    return Tagger(
        score_windows,
        Tokenizer.from_file(str(folder / "tokenizer.json")),
        read_tagger_settings(fitted["settings"]),
        fitted["classes"],
        {label: Threshold(**each) for label, each in fitted["thresholds"].items()},
    )
