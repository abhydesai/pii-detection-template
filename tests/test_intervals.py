"""An interval comes from resampling whole groups, and is the same on every run."""

from dataclasses import replace
from pathlib import Path

import pytest

from token_classification.records import Record, Span
from token_classification.scoring.errors import list_errors
from token_classification.scoring.exact_match import score
from token_classification.scoring.metrics import Metrics
from token_classification.use_case import load_use_case

TOY = Path(__file__).parent / "use_cases" / "toy"
ANN = Span(0, 3, "PERSON")
RECALL = ("micro", "recall")


def score_names(found: list[bool], group_of: list[str | None]) -> Metrics:
    """Score one record per value, whose one name was found or not."""
    records = [
        Record(str(n), "Ann left.", spans=(ANN,), group=group)
        for n, group in enumerate(group_of)
    ]
    predictions = {str(n): (ANN,) if hit else () for n, hit in enumerate(found)}
    return score(records, predictions, load_use_case(TOY), TOY)


def test_an_interval_holds_its_ratio_and_is_the_same_every_time() -> None:
    found = [n % 4 != 0 for n in range(40)]
    metrics = score_names(found, [None] * 40)
    interval = metrics.intervals[RECALL]
    assert interval is not None
    # Forty draws at 0.75 spread by about 0.07, so about 0.13 to each side.
    assert interval == pytest.approx((0.62, 0.87), abs=0.04)
    assert score_names(found, [None] * 40).intervals == metrics.intervals


def test_the_records_of_a_group_are_drawn_together() -> None:
    # Every second record is missed. In pairs of one found and one missed, each draw of
    # groups has the same recall, which draws of single records would not.
    found = [n % 2 == 0 for n in range(40)]
    pairs: list[str | None] = [f"group-{n // 2}" for n in range(40)]
    assert score_names(found, pairs).intervals[RECALL] == (0.5, 0.5)
    alone = score_names(found, [None] * 40).intervals[RECALL]
    assert alone is not None
    assert alone[0] < 0.4


def test_a_ratio_that_is_often_missing_and_a_single_group_get_no_interval() -> None:
    # The one prediction is absent from about a third of the draws, and so is precision.
    metrics = score_names([True] + [False] * 19, [None] * 20)
    assert metrics.ratios()["micro", "precision"] == 1
    assert metrics.intervals["micro", "precision"] is None
    assert metrics.intervals[RECALL] is not None
    assert score_names([True, False], ["one", "one"]).intervals[RECALL] is None


def test_the_macro_mean_gets_no_interval_when_a_class_in_it_has_none() -> None:
    place = Record("rare", "Oslo.", spans=(Span(0, 4, "PLACE"),))
    names = [Record(str(n), "Ann left.", spans=(ANN,)) for n in range(20)]
    predictions = {record.id: (ANN,) for record in names} | {"rare": ()}
    metrics = score([*names, place], predictions, load_use_case(TOY), TOY)
    assert metrics.ratios()["macro", "recall"] == 0.5
    assert metrics.intervals["classes", "PLACE", "recall"] is None
    assert metrics.intervals["macro", "recall"] is None
    assert metrics.intervals["classes", "PERSON", "recall"] == (1, 1)


def test_the_errors_hold_no_text_when_no_characters_are_asked_for() -> None:
    record = Record("a", "Ann met Bo.", spans=(ANN,))
    predictions = {"a": (replace(ANN, end=7),)}
    places = [("missed", 0, 3), ("wrong", 0, 7)]

    bare = list(list_errors([record], predictions, 0))
    assert [(line["error"], line["start"], line["end"]) for line in bare] == places
    assert all(line.keys() == {"id", "error", "start", "end", "label"} for line in bare)

    _, wrong = list_errors([record], predictions, 3)
    assert (wrong["before"], wrong["text"], wrong["after"]) == ("", "Ann met", " Bo")
