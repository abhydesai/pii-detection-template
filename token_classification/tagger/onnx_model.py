"""Runs an exported encoder on a CPU with ONNX Runtime, without `torch`."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime

from token_classification.tagger.batches import make_batch
from token_classification.tagger.predictor import ONNX_FILE, ScoreWindows
from token_classification.tagger.windows import Window


def load_onnx_model(folder: Path) -> ScoreWindows:
    """Return the function that scores windows with the folder's model.

    It takes a file the export wrote, which has one output. Any other file is left to
    ONNX Runtime to refuse.
    """
    session = onnxruntime.InferenceSession(
        folder / ONNX_FILE, providers=["CPUExecutionProvider"]
    )
    with_type_ids = "token_type_ids" in {each.name for each in session.get_inputs()}

    def score_windows(windows: Sequence[Window]) -> Sequence[np.ndarray]:
        (scores,) = session.run(None, make_batch(windows, with_type_ids))
        return list(np.asarray(scores))

    return score_windows
