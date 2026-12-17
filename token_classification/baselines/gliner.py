"""Runs a GLiNER checkpoint, with no training, and returns what it finds as spans."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from token_classification.join_predictors import join
from token_classification.records import Record, Span
from token_classification.use_case import InvalidSettings, build_settings

# A text to its words, each with its start and its end.
Splitter = Callable[[str], Iterable[tuple[str, int, int]]]


@dataclass(frozen=True)
class GlinerSettings:
    """What `predictor.settings` holds in a use case that uses GLiNER."""

    checkpoint: str  # its name on the Hugging Face Hub
    revision: str  # the checkpoint's pinned revision
    descriptions: dict[str, tuple[str, ...]]  # each class to what the model is asked
    lowest_score: float = 0.5  # that a span must have


class GlinerPredictor:
    """Returns the spans the model finds when it is asked for the classes."""

    def __init__(
        self,
        model: Any,
        descriptions: Mapping[str, Sequence[str]],
        lowest_score: float,
    ) -> None:
        self._model = model  # a `gliner.GLiNER`
        self._classes = {
            words: label for label, asked in descriptions.items() for words in asked
        }
        self._lowest_score = lowest_score

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the spans of each record, in the records' order."""
        split = self._model.data_processor.words_splitter
        longest = self._model.config.max_len
        pieces = [
            (at, start, piece)
            for at, record in enumerate(records)
            for start, piece in cut_at_whitespace(record.text, split, longest)
        ]
        found = self._model.inference(
            [piece for _, _, piece in pieces],
            list(self._classes),
            threshold=self._lowest_score,
        )
        spans: list[list[tuple[int, Span]]] = [[] for _ in records]
        for (at, start, _), entities in zip(pieces, found, strict=True):
            spans[at].extend((0, self._build_span(start, e)) for e in entities)
        return [join(of_record) for of_record in spans]

    def _build_span(self, start: int, entity: Mapping[str, Any]) -> Span:
        """Return the span in the text of what was found in the piece at `start`."""
        label = self._classes[entity["label"]]
        score = float(entity["score"])
        return Span(start + entity["start"], start + entity["end"], label, score)


def cut_at_whitespace(
    text: str, split: Splitter, longest: int
) -> Iterator[tuple[int, str]]:
    """Return pieces of at most `longest` words, each with its start in the text.

    The words are the model's own, which takes a comma as one. A run of more than
    `longest` of them without whitespace is cut between two of them. A text without words
    has no pieces. This does not look at the number of tokens the words become, which the
    tokenizer of some checkpoints limits too.
    """
    starts = [start for _, start, _ in split(text)]
    first = 0
    while first < len(starts):
        after = min(first + longest, len(starts))
        if after < len(starts):
            spaced = (i for i in range(after, first, -1) if text[starts[i] - 1].isspace())
            after = next(spaced, after)
        end = starts[after] if after < len(starts) else len(text)
        yield starts[first], text[starts[first] : end]
        first = after


def load(
    folder: Path | None, settings: Mapping[str, Any], classes: Sequence[str]
) -> GlinerPredictor:
    """Return the predictor of the settings. It has no fit, so `folder` is unused.

    The checkpoint is downloaded when it is used for the first time. This refuses the
    usual mistakes in the settings. It does not check that the checkpoint exists, which
    the download does, nor that two wordings differ in more than case or spaces.
    """
    given = build_settings(GlinerSettings, dict(settings), "predictor.settings")
    if set(given.descriptions) != set(classes):
        raise InvalidSettings(f"descriptions must give words to {', '.join(classes)}")
    words = [text for asked in given.descriptions.values() for text in asked]
    if not all(given.descriptions.values()) or not all(text.strip() for text in words):
        raise InvalidSettings(
            "descriptions must give each class words that are not empty"
        )
    if len(set(words)) < len(words):
        raise InvalidSettings("descriptions must give each class words of its own")
    if not 0 <= given.lowest_score < 1:
        raise InvalidSettings("lowest_score must be at least 0 and below 1")

    from gliner import GLiNER

    model = GLiNER.from_pretrained(given.checkpoint, revision=given.revision)
    return GlinerPredictor(model, given.descriptions, given.lowest_score)
