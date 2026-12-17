"""The tagger's settings."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from token_classification.use_case import InvalidSettings, build_settings


@dataclass(frozen=True)
class TaggerSettings:
    """What `predictor.settings` holds in a use case that uses the tagger."""

    encoder: str  # a checkpoint's name, or a folder that holds one
    revision: str  # the checkpoint's pinned revision. A folder has none, and ignores it
    epochs: int
    learning_rate: float
    batch_size: int  # in windows
    seed: int
    window_tokens: int = 512  # the longest input, special tokens included
    overlap_tokens: int = 128  # text tokens shared by two neighbouring windows
    thresholds: bool = False  # true sets a threshold per class on development


def read_tagger_settings(settings: Mapping[str, Any]) -> TaggerSettings:
    """Return the settings, refusing a wrong key, a wrong type or a number too low."""
    read = build_settings(TaggerSettings, dict(settings), "predictor.settings")
    for name in ("epochs", "learning_rate", "batch_size"):
        if getattr(read, name) <= 0:
            raise InvalidSettings(f"predictor.settings.{name} must be above 0")
    if read.seed < 0:
        raise InvalidSettings("predictor.settings.seed cannot be below 0")
    return read
