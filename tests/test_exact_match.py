"""Exact match counts spans as seqeval does, and reports no ratio where there is none."""

import random
import warnings
from pathlib import Path

import pytest
from seqeval.metrics import classification_report
from seqeval.metrics.sequence_labeling import get_entities

from token_classification.records import Record, Span
from token_classification.scoring.exact_match import count, score
from token_classification.scoring.metrics import Counts, Metrics
from token_classification.use_case import load_use_case

ANN = Span(0, 3, "PERSON")


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ([Span(0, 3, "PERSON", 0.4)], {"PERSON": Counts(1, 0, 0)}),
        ([Span(0, 3, "PLACE")], {"PERSON": Counts(0, 0, 1), "PLACE": Counts(0, 1, 0)}),
        ([Span(0, 4, "PERSON")], {"PERSON": Counts(0, 1, 1)}),
        ([], {"PERSON": Counts(0, 0, 1)}),
        ([ANN, Span(9, 12, "PERSON")], {"PERSON": Counts(1, 1, 0)}),
    ],
    ids=["a match", "a wrong class", "a wrong edge", "a missed span", "an extra span"],
)
def test_the_counts_of_one_record(
    predicted: list[Span], expected: dict[str, Counts]
) -> None:
    assert count([ANN], predicted) == expected


def test_a_ratio_with_nothing_under_it_is_none_and_left_out_of_the_macro_mean() -> None:
    metrics = Metrics(
        {"A": Counts(3, 1, 0), "B": Counts(0, 0, 2), "C": Counts(), "D": Counts(0, 1, 0)}
    )
    ratios = {name: counts.ratios() for name, counts in metrics.classes.items()}
    assert ratios["A"] == {"precision": 0.75, "recall": 1, "f1": pytest.approx(6 / 7)}
    assert ratios["B"] == {"precision": None, "recall": 0, "f1": 0}
    assert ratios["C"] == {"precision": None, "recall": None, "f1": None}
    assert ratios["D"] == {"precision": 0, "recall": None, "f1": 0}
    assert metrics.micro() == Counts(3, 2, 2)
    macro = {"precision": 0.375, "recall": 0.5, "f1": pytest.approx(2 / 7)}
    assert metrics.macro() == macro


def test_a_class_that_is_never_seen_is_in_the_scores() -> None:
    toy = Path(__file__).parent / "use_cases" / "toy"
    record = Record("a", "Ann left.", spans=(ANN,))
    metrics = score([record], {"a": (ANN,)}, load_use_case(toy), toy)
    assert metrics.classes == {"PERSON": Counts(1, 0, 0), "PLACE": Counts()}


CLASSES = ("PER", "ORG", "LOC")


def random_tags_and_spans(
    words: int, dice: random.Random
) -> tuple[list[str], list[Span]]:
    """Return IOB2 tags for words of three letters, and the same spans by character."""
    tags, spans = ["O"] * words, []
    word = 0
    while word < words:
        length = min(dice.randint(1, 3), words - word)
        if dice.random() < 0.5:
            label = dice.choice(CLASSES)
            inside = [f"I-{label}"] * (length - 1)
            tags[word : word + length] = [f"B-{label}", *inside]
            spans.append(Span(word * 4, (word + length) * 4 - 1, label))
        word += length
    return tags, spans


def test_the_scores_equal_those_of_seqeval_on_random_spans() -> None:
    dice = random.Random(1)
    for _ in range(50):
        sentences = [
            [random_tags_and_spans(words, dice) for _ in range(2)]
            for words in (dice.randint(1, 9) for _ in range(6))
        ]
        totals = dict.fromkeys(CLASSES, Counts())
        for (_, labelled), (_, predicted) in sentences:
            for label, counts in count(labelled, predicted).items():
                totals[label] += counts
        with warnings.catch_warnings():
            # It warns where it reports 0 for a ratio with nothing under it.
            warnings.simplefilter("ignore")
            report = classification_report(
                [labelled for (labelled, _), _ in sentences],
                [predicted for _, (predicted, _) in sentences],
                output_dict=True,
            )
        for name, counts in totals.items():
            # The report alone cannot tell this number when no span is right.
            predicted_tags = [tags for _, (tags, _) in sentences]
            theirs = sum(entity[0] == name for entity in get_entities(predicted_tags))
            assert counts.true_positives + counts.false_positives == theirs
        ours = {**totals, "micro avg": Metrics(totals).micro()}
        for name, counts in ours.items():
            theirs = report.get(name)
            if theirs is None:  # it leaves out a class that is nowhere
                assert counts == Counts()
                continue
            ratios = {key: value or 0 for key, value in counts.ratios().items()}
            assert ratios["precision"] == pytest.approx(theirs["precision"])
            assert ratios["recall"] == pytest.approx(theirs["recall"])
            assert ratios["f1"] == pytest.approx(theirs["f1-score"])
            support = counts.true_positives + counts.false_negatives
            assert support == theirs["support"]
