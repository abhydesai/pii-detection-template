"""The trial of a fit: the whole way from fit to scores, on a few records."""

import json
import math
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

from token_classification.command_line import CheckFailed
from token_classification.evaluate import evaluate
from token_classification.fit import create_fit_run_folder, load_fit, read_part
from token_classification.predict import predict
from token_classification.record_files import write_records
from token_classification.records import Record
from token_classification.use_case import PARTS, load_use_case

_RECORDS = 8  # of each part
# What the trial does not copy from the prepare run. The rest is what a reader kept there.
_NOT_KEPT = ("settings.yaml", "run.json", *(f"{part}.jsonl" for part in PARTS))


class TrialFailed(CheckFailed):
    """A trial that ran to its end and showed that the fit does not learn."""


def try_fit(use_case_folder: Path, prepare_run: Path) -> Path:
    """Fit, predict and evaluate on a few records, and return the run folder.

    `trial.json` is written last, so a run folder that has it is a trial that passed. This
    checks that the steps run and the loss falls. It does not judge the scores.
    """
    use_case = load_use_case(use_case_folder)
    fit_predictor = load_fit(use_case, use_case_folder)
    parts = {
        part: _choose(read_part(prepare_run, part, use_case))
        for part in ("train", "development")
    }
    run_folder = create_fit_run_folder("trial", use_case, use_case_folder, prepare_run)
    # A scorer looks for a reader's files beside the records.
    shutil.copytree(
        prepare_run, run_folder, ignore=_ignore_in(prepare_run), dirs_exist_ok=True
    )
    for part, records in parts.items():
        write_records(run_folder / f"{part}.jsonl", records)
    losses = fit_predictor(
        parts["train"],
        parts["development"],
        use_case.predictor.settings,
        use_case.classes,
        run_folder / "predictor",
    )
    _check_loss_falls(losses)
    evaluate_runs = []
    for part in parts:
        records_file = run_folder / f"{part}.jsonl"
        predict_run = predict(use_case_folder, records_file, run_folder)
        evaluate_runs.append(
            evaluate(use_case_folder, records_file, predict_run / "predictions.jsonl")
        )
    result = {"losses": list(losses), "evaluate_runs": evaluate_runs}
    text = json.dumps(result, indent=2, default=str) + "\n"
    (run_folder / "trial.json").write_text(text, "utf-8")
    return run_folder


def _ignore_in(prepare_run: Path) -> Callable[[str, list[str]], set[str]]:
    """Return what `copytree` leaves out: the files of the pipeline, and none in a folder
    a reader made."""

    def ignore(folder: str, names: list[str]) -> set[str]:
        return (
            set(_NOT_KEPT).intersection(names) if Path(folder) == prepare_run else set()
        )

    return ignore


def _choose(records: Sequence[Record]) -> list[Record]:
    """Return the first records that have spans, then others if those are too few."""
    return sorted(records, key=lambda record: not record.spans)[:_RECORDS]


def _check_loss_falls(losses: Sequence[float]) -> None:
    """Refuse a loss that did not fall. A fit without a loss returns an empty list.

    This compares the first epoch with the last, which shows a fit that learns nothing.
    It does not try to cover every way a training goes wrong.
    """
    if len(losses) == 1:
        raise TrialFailed("one epoch cannot show that the loss falls; set at least two")
    if not all(math.isfinite(loss) for loss in losses):
        raise TrialFailed(f"a loss is no finite number: {', '.join(map(str, losses))}")
    if losses and not losses[-1] < losses[0]:
        raise TrialFailed(
            f"the loss did not fall: {losses[0]:.4g} in the first epoch and "
            f"{losses[-1]:.4g} in the last"
        )
