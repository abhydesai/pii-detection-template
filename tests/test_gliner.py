"""What a GLiNER model finds becomes spans of the use case's classes.

`gliner` is not installed for the tests. A stand-in for its model finds words by their
form, and reads no further than its longest input, as the real one does.
"""

import re
import sys
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from token_classification.baselines.gliner import cut_at_whitespace, load
from token_classification.records import Record, Span
from token_classification.use_case import InvalidSettings

FORMS = {"a name": r"[A-Z][a-z]+", "a number": r"\d+"}
SETTINGS = {
    "checkpoint": "invented/model",
    "revision": "abc",
    "descriptions": {"PERSON": ["a name"], "CODE": ["a number"]},
    "lowest_score": 0.25,
}


def split(text: str) -> Iterator[tuple[str, int, int]]:
    """Return the words and the signs of the text, as GLiNER does."""
    for word in re.finditer(r"\w+|\S", text):
        yield word[0], word.start(), word.end()


class FormModel:
    """Finds words by their form, in the first four words of a text."""

    config = SimpleNamespace(max_len=4)
    data_processor = SimpleNamespace(words_splitter=split)

    def inference(
        self, texts: list[str], labels: list[str], threshold: float
    ) -> list[list[dict[str, Any]]]:
        """Return what each text has of the labels, with the threshold as the score."""
        return [
            [
                {"start": start, "end": end, "label": label, "score": threshold}
                for word, start, end in list(split(text))[: self.config.max_len]
                for label in labels
                if re.fullmatch(FORMS[label], word)
            ]
            for text in texts
        ]


@pytest.fixture
def loaded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Put a stand-in in the place of `gliner`, and return what it is asked to load."""
    asked = []

    def from_pretrained(name: str, revision: str) -> FormModel:
        asked.append((name, revision))
        return FormModel()

    gliner = ModuleType("gliner")
    vars(gliner).update(GLiNER=SimpleNamespace(from_pretrained=from_pretrained))
    monkeypatch.setitem(sys.modules, "gliner", gliner)
    return asked


def test_spans_keep_their_place_in_texts_longer_than_the_models_input(
    loaded: list[tuple[str, str]],
) -> None:
    texts = ["", "😀 Ann met\n\nBo, who had 12 and 7.", " \n", "Cy"]
    predictor = load(None, SETTINGS, ["PERSON", "CODE"])
    found = predictor.predict([Record(str(i), text) for i, text in enumerate(texts)])
    assert loaded == [("invented/model", "abc")]
    assert found == [
        [],
        [
            Span(2, 5, "PERSON", 0.25),
            Span(11, 13, "PERSON", 0.25),
            Span(23, 25, "CODE", 0.25),
            Span(30, 31, "CODE", 0.25),
        ],
        [],
        [Span(0, 2, "PERSON", 0.25)],
    ]


@pytest.mark.parametrize(
    ("text", "pieces"),
    [
        ("a b c", [(0, "a b c")]),
        ("a b c d", [(0, "a b c "), (6, "d")]),
        (" a bb cc,", [(1, "a bb "), (6, "cc,")]),  # the comma stays with its word
        ("a,b,c,d", [(0, "a,b"), (3, ",c,"), (6, "d")]),  # no whitespace to cut at
        (" ", []),
    ],
)
def test_a_text_is_cut_at_whitespace_where_it_has_some(
    text: str, pieces: list[tuple[int, str]]
) -> None:
    assert list(cut_at_whitespace(text, split, 3)) == pieces


def test_one_of_two_spans_that_overlap_is_kept(
    loaded: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    found = [
        {"start": 0, "end": 3, "label": "a name", "score": 0.6},
        {"start": 0, "end": 5, "label": "a number", "score": 0.9},
    ]
    monkeypatch.setattr(FormModel, "inference", lambda *_, **__: [found])
    predictor = load(None, SETTINGS, ["PERSON", "CODE"])
    assert predictor.predict([Record("a", "Ann 7")]) == [[Span(0, 5, "CODE", 0.9)]]


def test_a_class_can_be_asked_for_in_several_ways(loaded: list[tuple[str, str]]) -> None:
    settings = SETTINGS | {"descriptions": {"MASK": ["a name", "a number"]}}
    found = load(None, settings, ["MASK"]).predict([Record("a", "Ann 7")])
    assert found == [[Span(0, 3, "MASK", 0.25), Span(4, 5, "MASK", 0.25)]]


def test_settings_with_a_mistake_are_refused() -> None:
    for change, message in [
        ({"descriptions": {"PERSON": ["a name"]}}, "words to PERSON, CODE"),
        ({"descriptions": {"PERSON": ["a"], "CODE": ["a"]}}, "words of its own"),
        ({"descriptions": {"PERSON": ["a"], "CODE": [" "]}}, "not empty"),
        ({"descriptions": {"PERSON": ["a"], "CODE": []}}, "not empty"),
        ({"descriptions": {"PERSON": ["a"], "CODE": "b"}}, "must be a list"),
        ({"lowest_score": 1.0}, "below 1"),
    ]:
        with pytest.raises(InvalidSettings, match=message):
            load(None, SETTINGS | change, ["PERSON", "CODE"])
