"""Of spans that overlap one is kept, so the joined spans follow the contract."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from token_classification import join_predictors
from token_classification.join_predictors import join, load
from token_classification.predict import predict
from token_classification.record_files import read_predictions, write_records
from token_classification.records import InvalidRecord, Record, Span
from token_classification.use_case import InvalidSettings

CLASSES = ["CODE", "WORD"]


@pytest.mark.parametrize(
    ("first", "second", "kept"),
    [
        ((2, Span(0, 2, "A", 0.1)), (1, Span(1, 9, "B", 0.9)), 0),  # the priority
        ((2, Span(0, 9, "A")), (1, Span(1, 3, "B", 0.9)), 0),  # also with no score
        ((1, Span(0, 9, "A", 0.1)), (1, Span(1, 3, "B", 0.9)), 1),  # then the score
        ((1, Span(0, 9, "A")), (1, Span(1, 3, "B", 0.0)), 1),  # no score comes last
        ((1, Span(0, 3, "A", 0.5)), (1, Span(1, 9, "B", 0.5)), 1),  # then the length
        ((1, Span(0, 3, "A", 0.5)), (1, Span(2, 5, "B", 0.5)), 0),  # then the start
    ],
)
def test_one_of_two_spans_that_overlap_is_kept(
    first: tuple[int, Span], second: tuple[int, Span], kept: int
) -> None:
    both = [first, second]
    assert join(both) == [both[kept][1]]
    assert join(reversed(both)) == [both[kept][1]]


def test_spans_that_touch_or_overlap_only_a_dropped_span_are_all_kept() -> None:
    spans = [Span(6, 9, "A", 0.7), Span(2, 7, "B", 0.5), Span(0, 3, "A", 0.6)]
    touching = Span(3, 6, "B", 0.1)
    assert join((0, span) for span in [*spans, touching]) == [
        spans[2],
        touching,
        spans[0],
    ]


def rules_part(name: str, priority: int, pattern: str, label: str) -> dict[str, Any]:
    rule = {"name": name, "label": label, "pattern": pattern, "score": 0.5}
    load = "token_classification/rules/predictor.py:load"
    settings = {"rules": [rule]}
    return {"name": name, "priority": priority, "load": load, "settings": settings}


def test_each_records_spans_are_joined_by_the_parts_priorities() -> None:
    parts = [rules_part("words", 1, r"\w+", "WORD"), rules_part("codes", 2, "x1", "CODE")]
    records = [Record("a", "x1 b"), Record("b", "ab"), Record("c", "ax1b")]
    assert load(None, {"parts": parts}, CLASSES).predict(records) == [
        [Span(0, 2, "CODE", 0.5), Span(3, 4, "WORD", 0.5)],
        [Span(0, 2, "WORD", 0.5)],
        [Span(1, 3, "CODE", 0.5)],
    ]


def test_a_part_is_loaded_from_its_own_fit_run(tmp_path: Path) -> None:
    (tmp_path / "part.py").write_text(
        "from token_classification.rules.predictor import load as load_rules\n"
        "def load(folder, settings, classes):\n"
        "    word = (folder / 'word.txt').read_text()\n"
        "    rule = {'name': 'a', 'label': 'WORD', 'pattern': word, 'score': 1}\n"
        "    return load_rules(None, {'rules': [rule]}, classes)\n",
        "utf-8",
    )
    (tmp_path / "fit" / "predictor").mkdir(parents=True)
    (tmp_path / "fit" / "predictor" / "word.txt").write_text("Ann", "utf-8")
    part = {"name": "fitted", "priority": 1, "load": f"{tmp_path / 'part.py'}:load"}
    part["fit_run"] = str(tmp_path / "fit")
    predictor = load(None, {"parts": [part]}, CLASSES)
    assert predictor.predict([Record("a", "To Ann")]) == [[Span(3, 6, "WORD", 1.0)]]


def test_predict_joins_a_fitted_part_that_finds_only_some_of_the_classes(
    toy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(join_predictors, "REPO_ROOT", toy)  # a part's paths start here
    fit_folder = toy / "runs" / "fit" / "one" / "predictor"
    fit_folder.mkdir(parents=True)
    fitted = {
        "name": "fitted",
        "priority": 1,
        "load": "predictor.py:load",
        "fit_run": "runs/fit/one",
        "classes": ["PERSON"],
    }
    parts = [rules_part("places", 2, "Rome", "PLACE"), fitted]
    settings = yaml.safe_load((toy / "settings.yaml").read_text("utf-8"))
    join_file = "token_classification/join_predictors.py:load"
    settings["predictor"] = {"load": join_file, "settings": {"parts": parts}}
    (toy / "settings.yaml").write_text(yaml.safe_dump(settings), "utf-8")
    write_records(toy / "new.jsonl", [Record("new", "Cy in Rome")])

    (fit_folder / "words.json").write_text('{"Cy": "PERSON"}', "utf-8")
    run_folder = predict(toy, toy / "new.jsonl")
    found = (Span(0, 2, "PERSON"), Span(6, 10, "PLACE", 0.5))
    assert read_predictions(run_folder / "predictions.jsonl") == [("new", found)]
    (fit_folder / "words.json").write_text('{"Cy": "PLACE"}', "utf-8")
    with pytest.raises(InvalidRecord, match="PLACE"):
        predict(toy, toy / "new.jsonl")


def test_a_part_with_a_mistake_is_refused_by_its_name(tmp_path: Path) -> None:
    part = rules_part("codes", 1, "x", "CODE")
    for parts, message in [
        ([], "at least one"),
        ([part, part], "its own name"),
        ([rules_part("codes", 1, "(", "CODE")], "the part codes: the rule codes"),
        ([part | {"load": "none.py:load"}], "the part codes: none.py is not in"),
        ([part | {"classes": ["CODE", "X"]}], "the part codes: X is not a class"),
        ([part | {"classes": ["WORD"]}], "its label CODE is not a class"),
        ([part | {"fit_run": str(tmp_path)}], "the part codes: there is no folder"),
    ]:
        with pytest.raises(InvalidSettings, match=message):
            load(None, {"parts": parts}, CLASSES)
    with pytest.raises(InvalidSettings, match="its own fit_run"):
        load(tmp_path, {"parts": [part]}, CLASSES)
