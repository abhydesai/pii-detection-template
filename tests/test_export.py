"""An exported tagger gives the fitted one's spans, and runs without `torch`."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import onnxruntime
import pytest
import yaml
from transformers import DistilBertConfig, DistilBertForTokenClassification

from tests.tiny_encoder import CLASSES, invented_records, save_tiny_encoder
from token_classification.command_line import CheckFailed
from token_classification.predict import predict
from token_classification.record_files import (
    read_predictions,
    read_records,
    write_records,
)
from token_classification.records import Span
from token_classification.scoring.exact_match import count
from token_classification.scoring.metrics import Counts
from token_classification.tagger import export as export_module
from token_classification.tagger.export import export, main
from token_classification.tagger.fit import fit
from token_classification.tagger.onnx_model import load_onnx_model
from token_classification.tagger.timing import time_prediction
from token_classification.tagger.torch_model import load_torch_model
from token_classification.tagger.windows import Window
from token_classification.use_case import InvalidSettings

pytestmark = pytest.mark.usefixtures("on_a_cpu")

WITHOUT_TORCH = """
import sys
sys.modules["torch"] = sys.modules["transformers"] = None  # an import of them fails
from pathlib import Path
from token_classification.predict import predict
print(predict(*map(Path, sys.argv[1:])))
"""


@pytest.fixture
def fit_run(toy: Path) -> Path:
    """Return a fit run of a tiny tagger, made from the toy use case with a question."""
    settings = {
        "encoder": str(save_tiny_encoder(toy / "encoder")),
        "revision": "none",
        "epochs": 12,
        "learning_rate": 0.01,
        "batch_size": 4,
        "seed": 1,
        "window_tokens": 24,
        "overlap_tokens": 4,
        "thresholds": True,
    }
    path = toy / "settings.yaml"
    use_case = yaml.safe_load(path.read_text("utf-8"))
    use_case["has_question"] = True
    use_case["predictor"] = {"load": "token_classification/tagger/predictor.py:load"}
    path.write_text(yaml.safe_dump(use_case), "utf-8")
    records = invented_records("Who is named?")
    write_records(toy / "development.jsonl", records)
    folder = toy / "runs" / "fit" / "one"
    fit(records, records, settings, CLASSES, folder / "predictor")
    return folder


def without_scores(predict_run: Path) -> list[tuple[str, list[Span]]]:
    """Return the spans of a predict run by record id, without their scores."""
    return [
        (record_id, [Span(span.start, span.end, span.label) for span in spans])
        for record_id, spans in read_predictions(predict_run / "predictions.jsonl")
    ]


def test_the_exported_tagger_gives_the_same_spans_without_torch(
    toy: Path, fit_run: Path
) -> None:
    records = toy / "development.jsonl"
    original = without_scores(predict(toy, records, fit_run))
    assert any(spans for _, spans in original)

    run_folder = export(toy, fit_run, records)

    report = json.loads((run_folder / "export.json").read_text("utf-8"))
    assert report["records"] == 20
    assert report["micro_f1"]["full"] > 0.9
    labelled = read_records(records)
    assert not list(run_folder.rglob("*.safetensors"))
    for name in ("full", "8-bit"):
        done = subprocess.run(
            [sys.executable, "-c", WITHOUT_TORCH, toy, records, run_folder / name],
            capture_output=True,
            text=True,
            check=True,
        )
        found = without_scores(Path(done.stdout.strip()))
        assert len(found) == 20
        counts = [
            each
            for record, (_, spans) in zip(labelled, found, strict=True)
            for each in count(record.spans or (), spans).values()
        ]
        assert report["micro_f1"][name] == sum(counts, Counts()).ratios()["f1"]
        if name == "full":
            assert found == original
    sizes = [
        (run_folder / name / "predictor" / "model.onnx").stat().st_size
        for name in ("8-bit", "full")
    ]
    assert sizes[0] < sizes[1]


def test_an_export_that_breaks_off_leaves_no_predictor(
    toy: Path, fit_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def break_off(*_: object, **__: object) -> None:
        raise RuntimeError("broken off")

    monkeypatch.setattr(export_module, "quantize_dynamic", break_off)
    with pytest.raises(RuntimeError, match="broken off"):
        export(toy, fit_run, toy / "development.jsonl")
    assert not list((toy / "runs" / "export").rglob("predictor"))
    write_records(toy / "none.jsonl", [])
    with pytest.raises(InvalidSettings, match="no records to check"):
        export(toy, fit_run, toy / "none.jsonl")


def test_the_timing_takes_an_export_and_the_number_of_threads(
    toy: Path, fit_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = toy / "development.jsonl"
    with pytest.raises(InvalidSettings, match="has no exported predictor"):
        time_prediction(toy, fit_run, records)
    exported = export(toy, fit_run, records) / "8-bit"
    with pytest.raises(InvalidSettings, match="threads must be 1 or more"):
        time_prediction(toy, exported, records, threads=0)

    threads = []
    session = onnxruntime.InferenceSession

    def open_session(file: Path, options: Any, **others: Any) -> Any:
        threads.append(options.intra_op_num_threads)
        return session(file, options, **others)

    monkeypatch.setattr(onnxruntime, "InferenceSession", open_session)
    run_folder = time_prediction(toy, exported, records, threads=2)

    assert threads == [2]
    report = json.loads((run_folder / "timing.json").read_text("utf-8"))
    assert report["threads"] == 2
    assert sum(group["records"] for group in report["by_characters"].values()) == 20


def test_an_export_that_gives_other_spans_fails(
    toy: Path, fit_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write_another_model(fitted: Path, file: Path) -> None:
        untrained = toy / "untrained"
        save_tiny_encoder(untrained)
        config = json.loads((untrained / "config.json").read_text("utf-8"))
        config["id2label"] = {str(number): str(number) for number in range(5)}
        (untrained / "config.json").write_text(json.dumps(config), "utf-8")
        write_onnx(untrained, file)

    write_onnx = export_module._write_onnx
    monkeypatch.setattr(export_module, "_write_onnx", write_another_model)
    with pytest.raises(CheckFailed, match="other spans than the fitted one for .* of 20"):
        export(toy, fit_run, toy / "development.jsonl")
    assert not list((toy / "runs" / "export").rglob("model.onnx"))


def test_an_encoder_without_type_ids_gives_the_same_scores(tmp_path: Path) -> None:
    config = DistilBertConfig(
        vocab_size=50,
        max_position_embeddings=64,
        dim=32,
        n_layers=1,
        n_heads=2,
        hidden_dim=64,
    )
    DistilBertForTokenClassification(config).save_pretrained(tmp_path)
    export_module._write_onnx(tmp_path, tmp_path / "model.onnx")
    tokens = range(1, 6)
    windows = [Window([5] * n, [0] * n, 1, tokens, tokens) for n in (9, 30)]
    pairs = zip(
        load_torch_model(tmp_path, "cpu")(windows),
        load_onnx_model(tmp_path)(windows),
        strict=True,
    )
    for original, exported in pairs:
        assert exported == pytest.approx(original, abs=1e-4)


def test_an_export_is_refused_as_the_fit_run(toy: Path, fit_run: Path) -> None:
    (fit_run / "predictor" / "model.onnx").touch()
    with pytest.raises(InvalidSettings, match="is an export"):
        export(toy, fit_run, toy / "development.jsonl")


def test_the_command_names_a_fit_run_that_is_not_there(
    toy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_records(toy / "new.jsonl", invented_records()[:1])
    command = ["--use-case", str(toy), "--fit-run", str(toy / "none")]
    assert main([*command, "--records", str(toy / "new.jsonl")]) == 1
    assert "tagger.json" in capsys.readouterr().err
