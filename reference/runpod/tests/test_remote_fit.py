"""A remote fit brings back each seed's runs, and ends its pod on every way out."""

import csv
import json
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from reference.runpod import remote_fit
from reference.runpod.provider import RemoteFailed, Rental
from reference.runpod.remote_fit import fit_remotely
from reference.runpod.stop_signals import exit_on_stop_signals
from reference.runpod.tests.local_provider import LocalProvider
from token_classification import run_folder
from token_classification.prepare import prepare
from token_classification.record_files import write_records
from token_classification.records import InvalidRecord, Record
from token_classification.trial import try_fit
from token_classification.use_case import REPO_ROOT, InvalidSettings

_SMALL = Rental(card="small", hours=1)
_ON_SMALL = ["--card", "small", "--hours", "1"]


def commit_all(repo: Path, *options: str) -> None:
    commit = ["commit", "--quiet", "--message", "Change", *options]
    for command in (["add", "-A"], commit):
        author = ["-c", "user.name=Test", "-c", "user.email=test@example.org"]
        unsigned = ["-c", "commit.gpgsign=false"]
        subprocess.run(["git", "-C", repo, *author, *unsigned, *command], check=True)


@pytest.fixture
def use_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return the toy use case in a small git repo of its own."""
    repo = tmp_path / "repo"
    ignore = shutil.ignore_patterns("__pycache__", "runs")
    for folder in ("token_classification", "tests/use_cases/toy"):
        shutil.copytree(REPO_ROOT / folder, repo / folder, ignore=ignore)
    (repo / ".gitignore").write_text("runs/\n__pycache__/\n", "utf-8")
    toy = repo / "tests" / "use_cases" / "toy"
    subprocess.run(["git", "init", "--quiet", repo], check=True)
    commit_all(repo)
    for module in (remote_fit, run_folder):
        monkeypatch.setattr(module, "REPO_ROOT", repo)
    return toy


@pytest.fixture
def provider(tmp_path: Path) -> LocalProvider:
    return LocalProvider(tmp_path / "pods")


def test_each_seed_is_fitted_scored_and_copied_back(
    use_case: Path, provider: LocalProvider
) -> None:
    prepare_run = prepare(use_case)
    trial = try_fit(use_case, prepare_run)

    folder = fit_remotely(use_case, [3, 1], _SMALL, provider)

    run = json.loads((folder / "run.json").read_text("utf-8"))
    assert run["read_from"] == [str(trial), str(prepare_run)]
    assert (run["arguments"]["card"], run["arguments"]["hours"]) == ("small", 1)
    for seed in (3, 1):
        fit_run = folder / f"seed-{seed}" / "fit"
        assert (fit_run / "predictor" / "words.json").is_file()
        fitted = json.loads((fit_run / "run.json").read_text("utf-8"))
        assert (fitted["seed"], fitted["git_commit"]) == (seed, run["git_commit"])
        assert (fit_run / "predictor" / "seed.txt").read_text("utf-8") == str(seed)
        assert (folder / f"seed-{seed}" / "predict" / "predictions.jsonl").is_file()
    metrics = json.loads((folder / "seed-1/evaluate/metrics.json").read_text("utf-8"))
    with (folder / "seeds.csv").open(encoding="utf-8", newline="") as file:
        rows = {row["score"]: row for row in csv.DictReader(file)}
    micro = rows["micro.f1"]
    assert micro["seed 3"] == micro["seed 1"] == str(metrics["micro"]["f1"])
    assert float(micro["mean"]) == pytest.approx(metrics["micro"]["f1"])
    assert float(micro["standard deviation"]) == 0
    assert not list(folder.rglob("*.tar"))
    assert provider.ended == ["pod-small"]


def move_to_another_commit(use_case: Path) -> None:
    """Amend the commit, so the one before is in no branch any more."""
    (use_case / "new.txt").write_text("new", "utf-8")
    commit_all(run_folder.REPO_ROOT, "--amend")


@pytest.mark.parametrize("moment", ["the checks", "the pod's start"])
def test_every_run_has_the_commit_of_the_trial_when_the_repo_moves_on_meanwhile(
    moment: str, use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    tried = run_folder.git_commit()
    moves = (remote_fit, "read_part") if moment == "the checks" else (provider, "create")
    step = getattr(*moves)

    def move_on_and_go_on(*arguments: Any) -> Any:
        move_to_another_commit(use_case)
        return step(*arguments)

    monkeypatch.setattr(*moves, move_on_and_go_on)
    folder = fit_remotely(use_case, [1], _SMALL, provider)
    assert run_folder.git_commit() != tried
    for run in ("run.json", "seed-1/fit/run.json"):
        assert json.loads((folder / run).read_text("utf-8"))["git_commit"] == tried


def test_the_pod_is_ended_and_the_seeds_before_are_kept_after_a_failure(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    run = provider.run

    def fail_at_seed_2(pod: str, command: str) -> str:
        return run(pod, "exit 1" if "--seed 2" in command else command)

    monkeypatch.setattr(provider, "run", fail_at_seed_2)
    with pytest.raises(RemoteFailed):
        fit_remotely(use_case, [1, 2], _SMALL, provider)
    assert provider.ended == ["pod-small"]
    (folder,) = (use_case / "runs" / "remote-fit").iterdir()
    assert (folder / "seed-1" / "fit" / "predictor" / "words.json").is_file()
    header = (folder / "seeds.csv").read_text("utf-8").splitlines()[0]
    assert header == "score,seed 1,mean,standard deviation"


def test_the_pod_is_ended_after_an_interrupt(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))

    def interrupt(*_: object) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(provider, "run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        fit_remotely(use_case, [1], _SMALL, provider)
    assert provider.ended == ["pod-small"]


def test_the_pod_is_ended_when_nothing_can_be_printed_any_more(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))

    class ClosedTerminal:
        def write(self, text: str) -> None:
            raise BrokenPipeError

    def lose_the_terminal(*_: object) -> str:
        monkeypatch.setattr(sys, "stderr", ClosedTerminal())
        raise RemoteFailed("the run stopped")

    monkeypatch.setattr(provider, "run", lose_the_terminal)
    with pytest.raises(RemoteFailed, match="the run stopped"):
        fit_remotely(use_case, [1], _SMALL, provider)
    assert provider.ended == ["pod-small"]


def test_an_error_is_not_hidden_by_a_pod_that_cannot_be_ended(
    use_case: Path,
    provider: LocalProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    try_fit(use_case, prepare(use_case))

    def fail(problem: str) -> None:
        raise RemoteFailed(problem)

    def end_and_fail(pod: str) -> None:
        shutil.rmtree(provider.folder / pod)
        fail(f"{pod} may still run")

    monkeypatch.setattr(provider, "end", end_and_fail)
    with pytest.raises(RemoteFailed, match="may still run"):
        fit_remotely(use_case, [1], _SMALL, provider)
    capsys.readouterr()
    monkeypatch.setattr(provider, "run", lambda *_: fail("the fit failed"))
    with pytest.raises(RemoteFailed, match="the fit failed"):
        fit_remotely(use_case, [1], _SMALL, provider)
    assert "error: pod-small may still run" in capsys.readouterr().err


@pytest.fixture
def signals() -> Iterator[None]:
    """Put back what the command does on a signal."""
    stops = (signal.SIGTERM, signal.SIGHUP)
    before = {number: signal.getsignal(number) for number in stops}
    yield
    for number, handler in before.items():
        signal.signal(number, handler)


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_the_command_ends_the_pod_when_it_is_told_to_stop(
    number: int,
    use_case: Path,
    provider: LocalProvider,
    monkeypatch: pytest.MonkeyPatch,
    signals: None,
) -> None:
    try_fit(use_case, prepare(use_case))
    monkeypatch.setenv("RUNPOD_API_KEY", "key")
    monkeypatch.setattr(remote_fit, "RunPod", lambda key: provider)
    monkeypatch.setattr(provider, "run", lambda *_: os.kill(os.getpid(), number))
    with pytest.raises(SystemExit):
        remote_fit.main(["--use-case", str(use_case), "--seeds", "1,2", *_ON_SMALL])
    assert provider.ended == ["pod-small"]


def test_a_second_interrupt_does_not_stop_the_end_of_the_pod(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    end = provider.end

    def interrupt(*_: object) -> None:
        os.kill(os.getpid(), signal.SIGINT)

    def end_while_interrupted(pod: str) -> None:
        interrupt()
        end(pod)

    monkeypatch.setattr(provider, "run", interrupt)
    monkeypatch.setattr(provider, "end", end_while_interrupted)
    with pytest.raises(KeyboardInterrupt):
        fit_remotely(use_case, [1], _SMALL, provider)
    assert provider.ended == ["pod-small"]


def test_a_closed_terminal_does_not_stop_a_run_under_nohup(signals: None) -> None:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    exit_on_stop_signals()
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL


@pytest.mark.parametrize("key", ["", "secret\nkey"])
def test_the_command_refuses_a_missing_or_broken_key_without_showing_it(
    key: str,
    use_case: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", key)
    assert remote_fit.main(["--use-case", str(use_case), "--seeds", "1", *_ON_SMALL]) == 1
    printed = capsys.readouterr().err
    assert "RUNPOD_API_KEY" in printed and "secret" not in printed


def test_no_fit_runs_on_a_pod_whose_gpu_cannot_be_used(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    run = provider.run
    monkeypatch.setattr(
        provider,
        "run",
        lambda pod, command: run(pod, "exit 1" if "cuda" in command else command),
    )
    with pytest.raises(RemoteFailed):
        fit_remotely(use_case, [1], _SMALL, provider)
    assert not any("--seed" in command for command in provider.commands)
    assert provider.ended == ["pod-small"]


def test_a_fit_is_kept_when_the_scoring_after_it_fails(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    run = provider.run
    monkeypatch.setattr(
        provider,
        "run",
        lambda pod, command: run(pod, "exit 1" if " evaluate " in command else command),
    )
    with pytest.raises(RemoteFailed):
        fit_remotely(use_case, [1], _SMALL, provider)
    (folder,) = (use_case / "runs" / "remote-fit").glob("*/seed-1")
    assert (folder / "fit" / "predictor" / "words.json").is_file()


def test_a_copy_that_is_cut_short_is_made_again(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    copy_from = provider.copy_from
    copies = []

    def cut_the_first(pod: str, remote: str, file: Path) -> None:
        copies.append(remote)
        copy_from(pod, remote, file)
        if len(copies) == 1:
            file.write_bytes(file.read_bytes()[:100])

    monkeypatch.setattr(provider, "copy_from", cut_the_first)
    folder = fit_remotely(use_case, [1], _SMALL, provider)
    assert copies[:2] == ["fit.tar", "fit.tar"]
    assert (folder / "seed-1" / "fit" / "predictor" / "words.json").is_file()


def test_a_copy_with_another_hash_stops_the_run(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    monkeypatch.setattr(
        provider, "copy_from", lambda pod, remote, file: file.write_bytes(b"cut")
    )
    with pytest.raises(RemoteFailed, match="is not the same as on the pod"):
        fit_remotely(use_case, [1, 2], _SMALL, provider)
    assert not any("--seed 2" in command for command in provider.commands)
    assert provider.ended == ["pod-small"]


def test_no_pod_is_made_without_a_trial_at_the_commit(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provider, "create", lambda _: pytest.fail("a pod was made"))
    prepare_run = prepare(use_case)
    with pytest.raises(InvalidSettings, match="no trial of this use case has passed"):
        fit_remotely(use_case, [1], _SMALL, provider)
    try_fit(use_case, prepare_run)
    (use_case / "new.txt").touch()
    with pytest.raises(InvalidSettings, match="not committed"):
        fit_remotely(use_case, [1], _SMALL, provider)
    commit_all(use_case)
    with pytest.raises(InvalidSettings, match="no trial of this use case has passed"):
        fit_remotely(use_case, [1], _SMALL, provider)
    settings = use_case / "settings.yaml"
    committed = settings.read_text("utf-8")
    settings.write_text(committed + "# changed\n", "utf-8")
    try_fit(use_case, prepare_run)
    settings.write_text(committed, "utf-8")
    with pytest.raises(InvalidSettings, match="no trial of this use case has passed"):
        fit_remotely(use_case, [1], _SMALL, provider)
    try_fit(use_case, prepare_run)
    write_records(prepare_run / "test.jsonl", [Record("new", "Ann left.")])
    with pytest.raises(InvalidRecord, match="'new'.*unlabelled"):
        fit_remotely(use_case, [1], _SMALL, provider)
    shutil.rmtree(prepare_run)
    with pytest.raises(InvalidSettings, match="prepare run of the trial .* is gone"):
        fit_remotely(use_case, [1], _SMALL, provider)


@pytest.mark.parametrize("seeds", [[], [1, 1], [-1]])
def test_seeds_that_cannot_be_run_are_refused(
    seeds: list[int], use_case: Path, provider: LocalProvider
) -> None:
    with pytest.raises(InvalidSettings, match="seeds must hold"):
        fit_remotely(use_case, seeds, _SMALL, provider)


@pytest.mark.parametrize(
    ("card", "hours", "problem"),
    [
        (" ", "1", "card must"),
        ("small", "0", "hours must"),
        ("small", "nan", "hours must"),
    ],
)
def test_a_card_or_hours_that_cannot_be_rented_are_refused(
    card: str,
    hours: str,
    problem: str,
    use_case: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "key")
    rent = ["--card", card, "--hours", hours]
    assert remote_fit.main(["--use-case", str(use_case), "--seeds", "1", *rent]) == 1
    assert problem in capsys.readouterr().err


def test_the_command_shows_a_failure_at_the_provider_without_a_traceback(
    use_case: Path,
    provider: LocalProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    signals: None,
) -> None:
    try_fit(use_case, prepare(use_case))
    monkeypatch.setenv("RUNPOD_API_KEY", "key")
    monkeypatch.setattr(remote_fit, "RunPod", lambda key: provider)

    def refuse(rental: Rental) -> str:
        raise RemoteFailed("no such card")

    monkeypatch.setattr(provider, "create", refuse)
    command = ["--use-case", str(use_case), "--seeds", "1", *_ON_SMALL]
    assert remote_fit.main(command) == 1
    assert "error: no such card" in capsys.readouterr().err
