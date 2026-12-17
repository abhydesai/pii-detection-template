"""A tiny encoder learns invented records, and is saved, loaded and run."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Trainer

from tests.tiny_encoder import CLASSES, invented_records, save_tiny_encoder
from token_classification.predict import predict_spans
from token_classification.records import InvalidRecord, Record, Span
from token_classification.tagger import fit as fit_module
from token_classification.tagger.fit import fit
from token_classification.tagger.predictor import load
from token_classification.use_case import InvalidSettings

pytestmark = pytest.mark.usefixtures("on_a_cpu")


@pytest.fixture
def settings(tmp_path: Path) -> dict[str, Any]:
    return {
        "encoder": str(save_tiny_encoder(tmp_path / "encoder")),
        "revision": "none",
        "epochs": 25,
        "learning_rate": 0.01,
        "batch_size": 4,
        "seed": 1,
        "window_tokens": 24,
        "overlap_tokens": 4,
    }


def found_in(folder: Path, records: list[Record]) -> list[tuple[Span, ...]]:
    """Return the loaded predictor's spans, without their scores."""
    predicted = predict_spans(load(folder, {}, CLASSES), records, CLASSES)
    return [tuple(Span(s.start, s.end, s.label) for s in spans) for spans in predicted]


@pytest.mark.parametrize("question", [None, "Who is named?"])
def test_a_tiny_encoder_learns_its_records_and_gives_them_back_after_a_load(
    question: str | None, settings: dict[str, Any], tmp_path: Path
) -> None:
    records = invented_records(question)
    folder = tmp_path / "predictor"
    losses = fit(records, records, settings, CLASSES, folder)

    fitted = json.loads((folder / "tagger.json").read_text("utf-8"))
    assert losses == [epoch["loss"] for epoch in fitted["epochs"]]
    best = max(epoch["development_f1"] for epoch in fitted["epochs"])
    assert best > 0.95
    assert len(fitted["epochs"]) == 25
    assert fitted["epochs"][-1]["loss"] < fitted["epochs"][0]["loss"] / 2
    assert fitted["thresholds"] == {}  # unless the settings ask for them
    assert fitted["share_of_spans_the_tags_cannot_give_back"] == 0

    # The loaded predictor scores as the fit did.
    found = found_in(folder, records)
    labelled = {(r.id, span) for r in records for span in r.spans or ()}
    predicted = {
        (r.id, span) for r, spans in zip(records, found, strict=True) for span in spans
    }
    f1 = 2 * len(labelled & predicted) / (len(labelled) + len(predicted))
    assert f1 == pytest.approx(best)


def test_the_same_seed_gives_the_same_model(
    settings: dict[str, Any], tmp_path: Path
) -> None:
    records = invented_records()
    settings["epochs"] = 2
    weights = []
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        fit(records, records[:4], {**settings, "seed": seed}, CLASSES, tmp_path / name)
        weights.append((tmp_path / name / "model.safetensors").read_bytes())
    assert weights[0] == weights[1] != weights[2]


@pytest.mark.parametrize("scores", [[0.9, 0.1], [0.1, 0.9]], ids=["first", "last"])
@pytest.mark.parametrize("old_names", [False, True], ids=["new names", "old names"])
def test_the_epoch_with_the_best_development_score_is_the_one_saved(
    old_names: bool,
    scores: list[float],
    settings: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if old_names:  # as `bert-base-cased` has them
        file = Path(settings["encoder"]) / "model.safetensors"
        renamed = {
            name.replace("Norm.weight", "Norm.gamma").replace("Norm.bias", "Norm.beta"): w
            for name, w in load_file(file).items()
        }
        save_file(renamed, file, {"format": "pt"})
    epochs: list[dict[str, torch.Tensor]] = []

    class KeepsEachEpoch(Trainer):
        def save_model(self, *arguments: Any, **options: Any) -> None:
            assert self.model is not None
            weights = self.model.state_dict().items()
            epochs.append({name: weight.clone() for name, weight in weights})
            super().save_model(*arguments, **options)

    monkeypatch.setattr(fit_module, "Trainer", KeepsEachEpoch)
    made_up = iter(scores)
    monkeypatch.setattr(fit_module, "_micro_f1", lambda *_: next(made_up))
    records = invented_records()
    fit(records, records[:4], {**settings, "epochs": 2}, CLASSES, tmp_path / "fit")

    saved = load_file(tmp_path / "fit" / "model.safetensors")
    saved = {
        name.replace("Norm.gamma", "Norm.weight").replace("Norm.beta", "Norm.bias"): w
        for name, w in saved.items()
    }
    best = scores.index(max(scores))
    other = epochs[1 - best]
    assert any(
        "Norm" in name and not torch.equal(saved[name], other[name]) for name in saved
    )
    assert saved.keys() == epochs[best].keys()
    assert [n for n in saved if not torch.equal(saved[n], epochs[best][n])] == []


def test_a_training_whose_loss_is_no_number_fails_and_writes_no_predictor(
    settings: dict[str, Any], tmp_path: Path
) -> None:
    records = invented_records()
    settings.update(epochs=2, learning_rate=1e30)
    with pytest.raises(InvalidSettings, match="the loss of epoch . is (nan|inf)"):
        fit(records, records[:4], settings, CLASSES, tmp_path / "predictor")
    assert not (tmp_path / "predictor").exists()


def test_a_blank_training_record_is_left_out(
    settings: dict[str, Any], tmp_path: Path
) -> None:
    records = [*invented_records()[:4], Record("blank", " \n", spans=())]
    settings.update(epochs=2, batch_size=1)
    losses = fit(records, records, settings, CLASSES, tmp_path / "predictor")
    assert all(math.isfinite(loss) for loss in losses)
    with pytest.raises(InvalidSettings, match="no text to learn from"):
        fit(records[-1:], records, settings, CLASSES, tmp_path / "other")


def test_records_it_cannot_learn_from_are_refused(
    settings: dict[str, Any], tmp_path: Path
) -> None:
    records = invented_records()
    with pytest.raises(InvalidSettings, match="needs development records"):
        fit(records, [], settings, CLASSES, tmp_path / "predictor")
    with pytest.raises(InvalidRecord, match="'new': a training record must be labelled"):
        fit([Record("new", "Ann.")], records, settings, CLASSES, tmp_path / "predictor")


def test_a_load_without_a_fit_or_with_other_classes_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidSettings, match="--fit-run"):
        load(None, {}, CLASSES)
    (tmp_path / "tagger.json").write_text('{"classes": ["PLACE"]}', "utf-8")
    with pytest.raises(InvalidSettings, match="fitted on the classes PLACE, not PERSON"):
        load(tmp_path, {}, CLASSES)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"window_tokens": 65}, "window_tokens is 65, and .* takes 64"),
        ({"epochs": 0}, "epochs must be above 0"),
        ({"epoch": 3}, "unknown key: epoch"),
    ],
)
def test_settings_the_fit_cannot_run_with_are_refused(
    change: dict[str, Any], problem: str, settings: dict[str, Any], tmp_path: Path
) -> None:
    records = invented_records()
    with pytest.raises(InvalidSettings, match=problem):
        fit(records, records, {**settings, **change}, CLASSES, tmp_path / "predictor")
