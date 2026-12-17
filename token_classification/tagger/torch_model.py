"""Runs a fitted encoder with `torch`."""

import inspect
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, PreTrainedModel

from token_classification.tagger.batches import make_batch
from token_classification.tagger.predictor import ScoreWindows
from token_classification.tagger.windows import Window


def takes_type_ids(model: PreTrainedModel) -> bool:
    """Return whether the encoder tells the question from the text by type ids."""
    return "token_type_ids" in inspect.signature(model.forward).parameters


def load_torch_model(folder: Path) -> ScoreWindows:
    """Return the function that scores windows with the folder's model."""
    model = AutoModelForTokenClassification.from_pretrained(folder, dtype=torch.float32)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    model.to(device).eval()
    with_type_ids = takes_type_ids(model)

    def score_windows(windows: Sequence[Window]) -> Sequence[np.ndarray]:
        batch = make_batch(windows, with_type_ids)
        with torch.inference_mode():
            inputs = {name: torch.from_numpy(a).to(device) for name, a in batch.items()}
            return list(model(**inputs).logits.cpu().numpy())

    return score_windows
