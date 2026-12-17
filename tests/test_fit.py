"""Fit writes a predictor, and its trial goes from fit to scores on a few records."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.tiny_encoder import invented_records, save_tiny_encoder
from token_classification import trial
from token_classification.__main__ import main
from token_classification.fit import fit
from token_classification.predict import predict
from token_classification.prepare import prepare
from token_classification.record_files import (
    read_predictions,
    read_records,
    write_records,
)
from token_classification.records import InvalidRecord, Record, Span
from token_classification.trial import TrialFailed, try_fit
from token_classification.use_case import InvalidSettings


def set_predictor(toy: Path, **changes: Any) -> None:
    """Change keys of the toy use case's predictor. A value of `None` is as no key."""
    path = toy / "settings.yaml"
    settings = yaml.safe_load(path.read_text("utf-8"))
    settings["predictor"].update(changes)
    path.write_text(yaml.safe_dump(settings), "utf-8")


def fit_with_losses(losses: list[float]) -> Callable[..., Any]:
    """Return a fit that learns nothing and reports these losses."""
    return lambda *_: lambda *_: losses


def test_a_fitted_predictor_finds_the_words_of_the_training_records(toy: Path) -> None:
    set_predictor(toy, settings={"words": {}, "seed": 7})
    prepare_run = prepare(toy)

    fit_run = fit(toy, prepare_run)

    run = json.loads((fit_run / "run.json").read_text("utf-8"))
    assert (run["command"], run["seed"]) == ("fit", 7)
    assert run["read_from"] == [str(prepare_run)]
    predict_run = predict(toy, prepare_run / "test.jsonl", fit_run)
    assert read_predictions(predict_run / "predictions.jsonl")[0] == (
        "test-1",
        (Span(3, 7, "PLACE"), Span(9, 12, "PERSON")),
    )


def test_a_predictor_without_a_fit_is_refused_before_a_run_folder_is_made(
    toy: Path,
) -> None:
    set_predictor(toy, fit=None)
    prepare_run = prepare(toy)
    for command in (fit, try_fit):
        with pytest.raises(InvalidSettings, match="predictor.fit is not set"):
            command(toy, prepare_run)
    assert sorted(folder.name for folder in (toy / "runs").iterdir()) == ["prepare"]


@pytest.mark.usefixtures("on_a_cpu")
def test_a_trial_fits_the_tagger_on_a_few_records_and_scores_them(toy: Path) -> None:
    tagger = "token_classification/tagger"
    set_predictor(
        toy,
        fit=f"{tagger}/fit.py:fit",
        load=f"{tagger}/predictor.py:load",
        settings={
            "encoder": str(save_tiny_encoder(toy / "encoder")),
            "revision": "none",
            "epochs": 3,
            "learning_rate": 0.01,
            "batch_size": 4,
            "seed": 1,
            "window_tokens": 24,
            "overlap_tokens": 4,
        },
    )
    prepare_run = prepare(toy)
    write_records(
        prepare_run / "train.jsonl",
        [Record("no-span", "Hm.", spans=()), *invented_records()],
    )

    run_folder = try_fit(toy, prepare_run)

    tried = read_records(run_folder / "train.jsonl")
    assert [record.id for record in tried] == [f"r-{number}" for number in range(8)]
    result = json.loads((run_folder / "trial.json").read_text("utf-8"))
    assert len(result["losses"]) == 3
    assert result["losses"][-1] < result["losses"][0]
    scored = []
    for evaluate_run in map(Path, result["evaluate_runs"]):
        assert (evaluate_run / "metrics.json").is_file()
        run = json.loads((evaluate_run / "run.json").read_text("utf-8"))
        scored.append(Path(run["arguments"]["records"]).name)
    assert scored == ["train.jsonl", "development.jsonl"]


@pytest.mark.parametrize(
    ("losses", "problem"),
    [
        ([1.0, 0.5, 1.0], "did not fall: 1 in the first epoch and 1 in the last"),
        ([2.0, float("nan"), 1.0], "no finite number"),
        ([float("inf"), 1.0], "no finite number"),
        ([1.0], "at least two"),
    ],
)
def test_a_trial_whose_loss_does_not_fall_fails_and_leaves_no_result(
    losses: list[float], problem: str, toy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trial, "load_fit", fit_with_losses(losses))
    with pytest.raises(TrialFailed, match=problem):
        try_fit(toy, prepare(toy))
    assert not list((toy / "runs" / "trial").glob("*/trial.json"))


def test_an_unlabelled_training_record_is_refused(toy: Path) -> None:
    prepare_run = prepare(toy)
    write_records(prepare_run / "train.jsonl", [Record("new", "Ann left.")])
    with pytest.raises(InvalidRecord, match="'new'.*unlabelled"):
        fit(toy, prepare_run)


def test_a_scorer_finds_the_files_a_reader_kept_in_a_trial_too(toy: Path) -> None:
    (toy / "scorer.py").write_text(
        "from token_classification.scoring import exact_match\n"
        "def score(records, predictions, use_case, records_folder):\n"
        "    assert (records_folder / 'kept.jsonl').read_text() == 'kept'\n"
        "    return exact_match.score(records, predictions, use_case, records_folder)\n",
        "utf-8",
    )
    settings = (toy / "settings.yaml").read_text("utf-8")
    own_scorer = settings.replace(
        "token_classification/scoring/exact_match.py", "scorer.py"
    )
    (toy / "settings.yaml").write_text(own_scorer, "utf-8")
    prepare_run = prepare(toy)
    (prepare_run / "kept.jsonl").write_text("kept", "utf-8")
    (prepare_run / "words").mkdir()
    (prepare_run / "words" / "train.jsonl").write_text("kept", "utf-8")

    run_folder = try_fit(toy, prepare_run)

    assert (run_folder / "trial.json").is_file()
    assert (run_folder / "words" / "train.jsonl").read_text("utf-8") == "kept"
    run = json.loads((run_folder / "run.json").read_text("utf-8"))
    assert run["command"] == "trial"


def test_the_command_fits_and_with_trial_tries_the_fit(
    toy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["fit", "--use-case", str(toy), "--prepare-run", str(prepare(toy))]
    assert main(command) == 0
    assert (Path(capsys.readouterr().out.strip()) / "predictor").is_dir()
    assert main([*command, "--trial"]) == 0
    assert (Path(capsys.readouterr().out.strip()) / "trial.json").is_file()
    assert main([*command, "--trial", "--seed", "2"]) == 1
    assert "no --seed" in capsys.readouterr().err
