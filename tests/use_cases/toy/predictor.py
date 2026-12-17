"""Finds the words of a dictionary in a text. A fit adds the words of the labels."""

import json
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
    """Return the predictor, with the words of its fit or else those of the settings."""
    if folder is None:
        return DictionaryPredictor(settings["words"])
    return DictionaryPredictor(json.loads((folder / "words.json").read_text("utf-8")))


def fit(
    train: Sequence[Record],
    development: Sequence[Record],
    settings: Mapping[str, Any],
    classes: Sequence[str],
    folder: Path,
) -> list[float]:
    """Write the settings' words, those of the labelled spans and the seed. No loss."""
    found = {r.text[s.start : s.end]: s.label for r in train for s in r.spans or ()}
    text = json.dumps({**settings["words"], **found})
    (folder / "words.json").write_text(text, "utf-8")
    (folder / "seed.txt").write_text(str(settings.get("seed")), "utf-8")
    return []
