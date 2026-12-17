"""Predict writes checked spans for every record, and shows a predictor no labels."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from token_classification.__main__ import main
from token_classification.predict import predict, predict_spans
from token_classification.prepare import prepare
from token_classification.record_files import read_predictions, write_records
from token_classification.records import InvalidPredictions, InvalidRecord, Record, Span
from token_classification.use_case import InvalidSettings

RECORDS = [Record("a", "Ann left.", spans=(Span(0, 3, "PERSON"),)), Record("b", "Hm.")]


class FixedPredictor:
    """Returns the spans it was made with, and keeps the records it was given."""

    def __init__(self, spans: list[list[Span]]) -> None:
        self.spans = spans
        self.given: list[Record] = []

    def predict(self, records: Sequence[Record]) -> list[list[Span]]:
        """Return the same spans for any records."""
        self.given.extend(records)
        return self.spans


def test_a_prepared_file_is_predicted_in_its_order(toy: Path) -> None:
    prepare_run = prepare(toy)

    run_folder = predict(toy, prepare_run / "test.jsonl")

    assert read_predictions(run_folder / "predictions.jsonl") == [
        ("test-1", (Span(3, 7, "PLACE"), Span(9, 12, "PERSON"))),
        ("test-2", (Span(12, 14, "PERSON"), Span(20, 24, "PLACE"))),
        ("test-3", ()),
    ]
    run = json.loads((run_folder / "run.json").read_text("utf-8"))
    assert run["read_from"] == [str(prepare_run)]
    assert (run["command"], run["seed"]) == ("predict", None)
    assert run["arguments"]["fit_run"] is None
    settings = (toy / "settings.yaml").read_bytes()
    assert (run_folder / "settings.yaml").read_bytes() == settings


def test_a_file_of_unlabelled_records_is_predicted(toy: Path) -> None:
    write_records(toy / "new.jsonl", [Record("new", "Bo left.")])
    run_folder = predict(toy, toy / "new.jsonl")
    expected = [("new", (Span(0, 2, "PERSON"),))]
    assert read_predictions(run_folder / "predictions.jsonl") == expected


def test_a_fitted_predictor_is_loaded_from_the_folder_of_its_fit_run(toy: Path) -> None:
    loads_words = (
        "\n\nfrom token_classification.use_case import InvalidSettings\n"
        "def load_fitted(folder, settings, classes):\n"
        "    if folder is None:\n"
        "        raise InvalidSettings('give the run folder of a fit as --fit-run')\n"
        "    return DictionaryPredictor({(folder / 'word.txt').read_text(): 'PERSON'})\n"
    )
    with (toy / "predictor.py").open("a", encoding="utf-8") as file:
        file.write(loads_words)
    settings = (toy / "settings.yaml").read_text("utf-8")
    (toy / "settings.yaml").write_text(
        settings.replace("predictor.py:load", "predictor.py:load_fitted"), "utf-8"
    )
    fit_run = toy / "runs" / "fit" / "one"
    (fit_run / "predictor").mkdir(parents=True)
    (fit_run / "run.json").write_text("{}", "utf-8")
    (fit_run / "predictor" / "word.txt").write_text("Cy", "utf-8")
    write_records(toy / "new.jsonl", [Record("new", "Ann met Cy.")])

    run_folder = predict(toy, toy / "new.jsonl", fit_run)

    expected = [("new", (Span(8, 10, "PERSON"),))]
    assert read_predictions(run_folder / "predictions.jsonl") == expected
    run = json.loads((run_folder / "run.json").read_text("utf-8"))
    assert run["read_from"] == [str(fit_run)]
    with pytest.raises(InvalidSettings, match="--fit-run"):
        predict(toy, toy / "new.jsonl")


def test_the_predictor_is_given_no_labels() -> None:
    predictor = FixedPredictor([[], []])
    predict_spans(predictor, RECORDS, ["PERSON"])
    assert [(r.id, r.text, r.spans) for r in predictor.given] == [
        ("a", "Ann left.", None),
        ("b", "Hm.", None),
    ]


def test_a_span_outside_its_text_is_refused_with_the_records_id() -> None:
    predictor = FixedPredictor([[], [Span(0, 9, "PERSON")]])
    with pytest.raises(InvalidRecord, match="'b'.*outside the text"):
        predict_spans(predictor, RECORDS, ["PERSON"])


def test_a_score_that_is_no_number_is_refused_with_the_records_id() -> None:
    predictor = FixedPredictor([[], [Span(0, 2, "PERSON", float("nan"))]])
    with pytest.raises(InvalidRecord, match="'b'.*score"):
        predict_spans(predictor, RECORDS, ["PERSON"])


def test_a_predictor_that_skips_a_record_is_refused() -> None:
    with pytest.raises(InvalidPredictions, match="1 lists of spans for 2 records"):
        predict_spans(FixedPredictor([[]]), RECORDS, ["PERSON"])


def test_the_command_takes_the_records_and_names_a_fit_run_without_a_predictor(
    toy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_records(toy / "new.jsonl", [Record("new", "Bo left.")])
    command = ["predict", "--use-case", str(toy), "--records", str(toy / "new.jsonl")]
    assert main(command) == 0
    assert (Path(capsys.readouterr().out.strip()) / "predictions.jsonl").is_file()

    assert main([*command, "--fit-run", str(toy)]) == 1
    assert "has no folder named predictor" in capsys.readouterr().err

    # The run folder in place of the file in it, which is an easy slip.
    assert main([*command[:-1], str(prepare(toy))]) == 1
    assert capsys.readouterr().err.startswith("error: ")
