"""Thresholds are chosen per class on development records, stored, and applied."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.tiny_encoder import CLASSES, invented_records, save_tiny_encoder
from token_classification.records import Record, Span
from token_classification.tagger import fit as fit_module
from token_classification.tagger.fit import fit
from token_classification.tagger.predictor import load
from token_classification.tagger.thresholds import (
    Threshold,
    choose_thresholds,
    keep_above,
)

TEXT = "abcdefgh"


def choose(scores: str, labelled: int) -> Threshold:
    """Return the threshold for spans such as `0.9+ 0.4-`, a right and a wrong one."""
    found, right = [], []
    for place, written in enumerate(scores.split()):
        found.append(Span(place, place + 1, "PERSON", float(written[:-1])))
        if written.endswith("+"):
            right.append(Span(place, place + 1, "PERSON"))
    missed = [Span(7 - n, 8 - n, "PERSON") for n in range(labelled - len(right))]
    record = Record("a", TEXT, spans=(*right, *missed))
    return choose_thresholds([record], [found], CLASSES)["PERSON"]


@pytest.mark.parametrize(
    ("scores", "labelled", "threshold", "f1", "without"),
    [
        ("0.9+ 0.3-", 1, 0.6, 1.0, 2 / 3),  # the wrong one has the lower score
        ("0.9+ 0.3+", 2, 0.0, 1.0, 1.0),  # nothing to gain
        ("0.9- 0.3+", 1, 0.0, 2 / 3, 2 / 3),  # the right one has the lower score
        ("0.9+ 0.5- 0.5+ 0.1-", 2, 0.3, 0.8, 2 / 3),  # equal scores stay together
        ("0.8+ 0.6- 0.4+ 0.2+ 0.1-", 3, 0.15, 6 / 7, 0.75),
        ("0.9-", 1, 0.0, 0.0, 0.0),  # no value helps
        ("", 1, 0.0, 0.0, 0.0),  # nothing was predicted
    ],
)
def test_the_lowest_threshold_with_the_best_f1_is_chosen(
    scores: str, labelled: int, threshold: float, f1: float, without: float
) -> None:
    chosen = choose(scores, labelled)
    assert chosen.score == pytest.approx(threshold)
    assert chosen.development_f1 == pytest.approx(f1)
    assert chosen.development_f1_without == pytest.approx(without)


def test_the_lowest_of_two_thresholds_with_one_f1_is_chosen() -> None:
    # Of 2 labelled spans: 2 of 4 found spans right is 2/3, and so is 1 of 1.
    chosen = choose("0.9+ 0.7- 0.5- 0.3+", 2)
    assert (chosen.score, chosen.development_f1) == (0.0, pytest.approx(2 / 3))


def test_a_class_with_no_labelled_span_gets_no_threshold_and_keeps_its_spans() -> None:
    record = Record("a", TEXT, spans=(Span(0, 1, "PERSON"),))
    found = [Span(0, 1, "PERSON", 0.9), Span(1, 2, "PERSON", 0.1), Span(2, 3, "PLACE", 0)]
    thresholds = choose_thresholds([record], [found], CLASSES)
    assert list(thresholds) == ["PERSON"]
    assert keep_above(found, thresholds) == [found[0], found[2]]


@pytest.mark.usefixtures("on_a_cpu")
def test_a_fit_stores_its_thresholds_and_a_load_applies_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = invented_records()
    settings: dict[str, Any] = {
        "encoder": str(save_tiny_encoder(tmp_path / "encoder")),
        "revision": "none",
        "epochs": 12,
        "learning_rate": 0.01,
        "batch_size": 4,
        "seed": 1,
        "window_tokens": 24,
        "overlap_tokens": 4,
        "thresholds": True,
    }
    seen: list[Any] = []

    def choose_and_keep(*arguments: Any) -> dict[str, Threshold]:
        seen.extend(arguments)
        return {"PERSON": Threshold(2.0, 0.5, 0.4)}  # above any score

    fit(records, records[:8], settings, CLASSES, tmp_path / "real")
    fitted = json.loads((tmp_path / "real" / "tagger.json").read_text("utf-8"))
    assert list(fitted["thresholds"]) == CLASSES
    for threshold in fitted["thresholds"].values():
        assert threshold["development_f1"] >= threshold["development_f1_without"]

    monkeypatch.setattr(fit_module, "choose_thresholds", choose_and_keep)
    fit(records, records[:8], settings, CLASSES, tmp_path / "high")
    development, predicted, _ = seen
    assert development == records[:8]
    assert "PERSON" in {span.label for spans in predicted for span in spans}
    predicted = load(tmp_path / "high", {}, CLASSES).predict(records[:8])
    assert {span.label for spans in predicted for span in spans} == {"PLACE"}
