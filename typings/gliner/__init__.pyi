"""The part of `gliner` that is used here. The package is not installed for the checks."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

class _Config:
    max_len: int

class _DataProcessor:
    words_splitter: Callable[[str], Iterable[tuple[str, int, int]]]

class GLiNER:
    config: _Config
    data_processor: _DataProcessor
    @classmethod
    def from_pretrained(cls, model_id: str, *, revision: str | None = None) -> GLiNER: ...
    def inference(
        self, texts: list[str], labels: list[str], *, threshold: float = 0.5
    ) -> Sequence[Sequence[dict[str, Any]]]: ...
