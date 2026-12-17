"""Evaluate scores predictions only when they go with the records, one for one."""

import json
from pathlib import Path

import pytest

from token_classification.__main__ import main
from token_classification.evaluate import evaluate
from token_classification.record_files import write_predictions, write_records
from token_classification.records import InvalidPredictions, InvalidRecord, Record, Span

ANN = Span(0, 3, "PERSON")


def test_the_toy_use_case_is_prepared_predicted_and_scored(
    toy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def run(command: str, *arguments: str) -> Path:
        assert main([command, "--use-case", str(toy), *arguments]) == 0
        return Path(capsys.readouterr().out.strip())

    prepare_run = run("prepare")
    records = ["--records", str(prepare_run / "test.jsonl")]
    predict_run = run("predict", *records)
    predictions = ["--predictions", str(predict_run / "predictions.jsonl")]
    evaluate_run = run("evaluate", *records, *predictions)

    metrics = json.loads((evaluate_run / "metrics.json").read_text("utf-8"))
    # The dictionary does not know the name Cy, the one miss among five spans.
    intervals = metrics["micro"].pop("intervals")
    assert 0 <= intervals["recall"][0] <= 0.8 <= intervals["recall"][1] <= 1
    assert metrics["micro"] == {
        "true_positives": 4,
        "false_positives": 0,
        "false_negatives": 1,
        "precision": 1.0,
        "recall": 0.8,
        "f1": pytest.approx(8 / 9),
    }
    assert metrics["classes"]["PLACE"]["f1"] == 1.0
    assert metrics["macro"]["recall"] == pytest.approx((2 / 3 + 1) / 2)
    errors = (evaluate_run / "errors.jsonl").read_text("utf-8").splitlines()
    assert [json.loads(line) for line in errors] == [
        {
            "id": "test-2",
            "error": "missed",
            "start": 0,
            "end": 2,
            "label": "PERSON",
            "before": "",
            "text": "Cy",
            "after": " wrote to Bo from Oslo.",
        }
    ]
    read_from = json.loads((evaluate_run / "run.json").read_text("utf-8"))["read_from"]
    assert read_from == [str(prepare_run), str(predict_run)]


def test_the_evaluation_settings_reach_the_files(toy: Path) -> None:
    records = [
        Record(str(n), "Ann left.", spans=(ANN,) if n % 3 else ()) for n in range(9)
    ]
    write_records(toy / "records.jsonl", records)
    found = [(str(n), (ANN,) if n % 2 else ()) for n in range(9)]
    write_predictions(toy / "predictions.jsonl", found)
    settings = (toy / "settings.yaml").read_text("utf-8")

    def run(resamples: int) -> tuple[str, str]:
        added = f"evaluation: {{resamples: {resamples}, characters_around: 0}}\n"
        (toy / "settings.yaml").write_text(settings + added, "utf-8")
        folder = evaluate(toy, toy / "records.jsonl", toy / "predictions.jsonl")
        names = ("errors.jsonl", "metrics.json")
        errors, metrics = ((folder / name).read_text("utf-8") for name in names)
        return errors, metrics

    errors, metrics = run(100)
    assert "missed" in errors
    assert "Ann" not in errors
    assert run(101)[1] != metrics


@pytest.mark.parametrize(
    ("predictions", "problem"),
    [
        ([("a", ())], "1 ids of the predictions are missing, such as 'b'"),
        ([("a", ()), ("b", ()), ("c", ())], "have no record, such as 'c'"),
        ([("a", ()), ("b", ()), ("a", ())], "are repeated, such as 'a'"),
    ],
)
def test_predictions_with_other_ids_than_the_records_are_refused(
    predictions: list[tuple[str, tuple[Span, ...]]], problem: str, toy: Path
) -> None:
    records = [Record("a", "Ann left.", spans=(ANN,)), Record("b", "Hm.", spans=())]
    write_records(toy / "records.jsonl", records)
    write_predictions(toy / "predictions.jsonl", predictions)
    with pytest.raises(InvalidPredictions, match=problem):
        evaluate(toy, toy / "records.jsonl", toy / "predictions.jsonl")
    assert not (toy / "runs").exists()


def test_an_unlabelled_record_is_refused(toy: Path) -> None:
    write_records(toy / "records.jsonl", [Record("a", "Ann left.")])
    write_predictions(toy / "predictions.jsonl", [("a", ())])
    with pytest.raises(InvalidRecord, match="'a': it is unlabelled"):
        evaluate(toy, toy / "records.jsonl", toy / "predictions.jsonl")


def test_a_predicted_span_outside_the_text_is_named_as_a_prediction(toy: Path) -> None:
    write_records(toy / "records.jsonl", [Record("a", "Ann", spans=())])
    write_predictions(toy / "predictions.jsonl", [("a", (Span(0, 9, "PERSON"),))])
    with pytest.raises(InvalidPredictions, match="in the predictions, .*outside"):
        evaluate(toy, toy / "records.jsonl", toy / "predictions.jsonl")


def test_a_scorer_finds_the_files_beside_the_records_through_a_link(toy: Path) -> None:
    (toy / "scorer.py").write_text(
        "from token_classification.scoring import exact_match\n"
        "def score(records, predictions, use_case, records_folder):\n"
        "    assert (records_folder / 'kept.jsonl').is_file()\n"
        "    return exact_match.score(records, predictions, use_case, records_folder)\n",
        "utf-8",
    )
    settings = (toy / "settings.yaml").read_text("utf-8")
    own = settings.replace("token_classification/scoring/exact_match.py", "scorer.py")
    (toy / "settings.yaml").write_text(own, "utf-8")
    (toy / "prepared").mkdir()
    (toy / "prepared" / "kept.jsonl").touch()
    write_records(toy / "prepared" / "test.jsonl", [Record("a", "Ann.", spans=(ANN,))])
    (toy / "latest.jsonl").symlink_to(toy / "prepared" / "test.jsonl")
    write_predictions(toy / "predictions.jsonl", [("a", (ANN,))])

    run_folder = evaluate(toy, toy / "latest.jsonl", toy / "predictions.jsonl")

    assert (run_folder / "metrics.json").is_file()
