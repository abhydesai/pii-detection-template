"""Puts windows together into the arrays the encoder takes."""

from collections.abc import Sequence

import numpy as np

from token_classification.tagger.windows import Window


def make_batch(windows: Sequence[Window], takes_type_ids: bool) -> dict[str, np.ndarray]:
    """Return the windows as rows of one length, with the shorter ones padded at the end.

    The padding is masked, so its id has no effect and is 0 for every encoder.
    """
    batch = {
        "input_ids": pad([window.input_ids for window in windows], 0),
        "attention_mask": pad([[1] * len(window.input_ids) for window in windows], 0),
    }
    if takes_type_ids:
        batch["token_type_ids"] = pad([window.type_ids for window in windows], 0)
    return batch


def pad(rows: Sequence[Sequence[int]], value: int) -> np.ndarray:
    """Return the rows as one array, with the value after the end of the shorter ones."""
    padded = np.full((len(rows), max(map(len, rows))), value, dtype=np.int64)
    for row, values in zip(padded, rows, strict=True):
        row[: len(values)] = values
    return padded
