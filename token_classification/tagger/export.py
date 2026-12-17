"""Writes a fitted tagger as ONNX files that predict on a CPU without `torch`."""

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForTokenClassification

from token_classification.command_line import CheckFailed, run_and_print
from token_classification.predict import predict_spans
from token_classification.record_files import read_records
from token_classification.records import Record, Span, check_labelled, check_records
from token_classification.run_folder import create_run_folder, find_run_folders
from token_classification.scoring.exact_match import count
from token_classification.scoring.metrics import Counts
from token_classification.tagger.predictor import (
    ONNX_FILE,
    build_tagger,
    check_classes,
    load,
)
from token_classification.tagger.torch_model import load_torch_model, takes_type_ids
from token_classification.use_case import InvalidSettings, load_use_case


def export(use_case_folder: Path, fit_run: Path, records_file: Path) -> Path:
    """Write the model in full and in 8 bits, and return the run folder.

    `full/` and `8-bit/` each hold a `predictor/`, so Predict takes either as its fit run.
    The full one must give the fitted model's spans on every record of the file.
    """
    use_case = load_use_case(use_case_folder)
    records = read_records(records_file)
    check_records(records, use_case.classes, use_case.has_question)
    check_labelled(records)
    if not records:
        raise InvalidSettings(f"{records_file} has no records to check the export on")
    fitted = fit_run / "predictor"
    check_classes(fitted, use_case.classes)
    if (fitted / ONNX_FILE).is_file():
        raise InvalidSettings(
            f"{fit_run} is an export; give the fit run it was made from"
        )
    original = build_tagger(fitted, load_torch_model(fitted, "cpu"))
    run_folder = create_run_folder(
        use_case_folder,
        "export",
        use_case.name,
        {"use_case": use_case_folder, "fit_run": fit_run, "records": records_file},
        find_run_folders([fit_run, records_file]),
    )
    full, small = (run_folder / name / "predictor" for name in ("full", "8-bit"))
    try:
        for folder in (full, small):
            folder.mkdir(parents=True)
            for name in ("tagger.json", "tokenizer.json"):
                shutil.copyfile(fitted / name, folder / name)
        _write_onnx(fitted, full / ONNX_FILE)
        quantize_dynamic(full / ONNX_FILE, small / ONNX_FILE, weight_type=QuantType.QInt8)
        expected = predict_spans(original, records, use_case.classes)
        found = {
            name: predict_spans(
                load(folder, {}, use_case.classes), records, use_case.classes
            )
            for name, folder in (("full", full), ("8-bit", small))
        }
        _check_same_spans(records, expected, found["full"])
    except BaseException:
        # So that Predict cannot be given a model that was not checked.
        shutil.rmtree(full, ignore_errors=True)
        shutil.rmtree(small, ignore_errors=True)
        raise
    report = {
        "records": len(records),
        "micro_f1": {name: _micro_f1(records, spans) for name, spans in found.items()},
    }
    text = json.dumps(report, indent=2) + "\n"
    (run_folder / "export.json").write_text(text, "utf-8")
    return run_folder


def _write_onnx(fitted: Path, file: Path) -> None:
    model = AutoModelForTokenClassification.from_pretrained(fitted, dtype=torch.float32)
    names = ["input_ids", "attention_mask"]
    if takes_type_ids(model):
        names.append("token_type_ids")
    # Any batch and any length of it can be run, whatever the example's are.
    sizes = {0: torch.export.Dim("windows"), 1: torch.export.Dim("tokens")}
    program = torch.onnx.export(
        model.eval(),
        kwargs={name: torch.ones(2, 8, dtype=torch.long) for name in names},
        dynamic_shapes=dict.fromkeys(names, sizes),
        output_names=["scores"],
        dynamo=True,
        verbose=False,
    )
    assert program is not None  # it is only for the older exporter, without `dynamo`
    program.save(str(file))


def _check_same_spans(
    records: Sequence[Record],
    expected: Sequence[Sequence[Span]],
    found: Sequence[Sequence[Span]],
) -> None:
    """Refuse other spans. Their scores can differ in the last digits, so they are not
    compared."""
    differ = [
        record.id
        for record, *both in zip(records, expected, found, strict=True)
        if len({tuple((s.start, s.end, s.label) for s in spans) for spans in both}) > 1
    ]
    if differ:
        raise CheckFailed(
            f"the ONNX model gives other spans than the fitted one for {len(differ)} of "
            f"{len(records)} records, such as {differ[0]!r}"
        )


def _micro_f1(records: Sequence[Record], found: Sequence[Sequence[Span]]) -> float | None:
    """Return the F1 over all classes under exact match."""
    total = Counts()
    for record, spans in zip(records, found, strict=True):
        total = sum(count(record.spans or (), spans).values(), total)
    return total.ratios()["f1"]


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the export, print its run folder and return the exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m token_classification.tagger.export", description=__doc__
    )
    for option, name, metavar in (
        ("--use-case", "use_case_folder", "FOLDER"),
        ("--fit-run", "fit_run", "FOLDER"),
        ("--records", "records_file", "FILE"),
    ):
        parser.add_argument(option, dest=name, type=Path, required=True, metavar=metavar)
    return run_and_print(export, vars(parser.parse_args(arguments)))


if __name__ == "__main__":
    sys.exit(main())
