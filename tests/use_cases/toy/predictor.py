"""Finds the words of a dictionary in a text. It has no fit."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from token_classification.records import Record, Span


class DictionaryPredictor:
    """Gives every word of the dictionary the dictionary's class for it."""

    def __init__(self, words: Mapping[str, str]) -> None:
        self.words = words

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the spans of each record, in the records' order."""
        return [
            [
                Span(word.start(), word.end(), self.words[word[0]])
                for word in re.finditer(r"\w+", record.text)
                if word[0] in self.words
            ]
            for record in records
        ]


def load(
    folder: Path | None, settings: Mapping[str, Any], classes: Sequence[str]
) -> DictionaryPredictor:
    """Return the predictor. Its words come from the settings, so it needs no folder."""
    return DictionaryPredictor(settings["words"])
