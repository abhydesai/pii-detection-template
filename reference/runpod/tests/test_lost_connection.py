"""A remote fit goes on through a broken connection, and stops at the pod's hour limit."""

import time
from pathlib import Path

import pytest

from reference.runpod import reconnecting_pod
from reference.runpod.provider import RemoteFailed, Rental
from reference.runpod.remote_fit import fit_remotely
from reference.runpod.tests.local_provider import LocalProvider
from token_classification.prepare import prepare
from token_classification.trial import try_fit

_SMALL = Rental(card="small", hours=1)


def test_each_command_runs_once_and_is_copied_back_when_the_connection_breaks(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    provider.lose_after = [
        "repo.bundle",  # as it is copied to the pod
        "mkdir setup.started",  # as the setup starts
        "mkdir seed-1-fit.started",
        "cat seed-1-fit.code",  # while the fit runs or once it is done
        "cat seed-1-predict.out",
        "sha256sum",  # as a copy back is packed
        "predict.tar",  # as it is copied back
    ]
    on_pod = provider.folder / "pod-small" / "repo" / "tests" / "use_cases" / "toy"
    fits: list[Path] = []
    end = provider.end

    def count_the_fits_and_end(pod: str) -> None:
        fits.extend(on_pod.glob("runs/fit/*"))
        end(pod)

    monkeypatch.setattr(provider, "end", count_the_fits_and_end)
    folder = fit_remotely(use_case, [1], _SMALL, provider)
    assert not provider.lose_after
    assert (folder / "seed-1" / "fit" / "predictor" / "words.json").is_file()
    assert (folder / "seed-1" / "evaluate" / "metrics.json").is_file()
    assert len(fits) == 1
    assert provider.ended == ["pod-small"]


def test_a_pod_that_cannot_be_reached_by_its_hour_limit_is_ended(
    use_case: Path, provider: LocalProvider
) -> None:
    try_fit(use_case, prepare(use_case))
    provider.unreachable = True
    with pytest.raises(RemoteFailed, match="before its hour limit"):
        fit_remotely(use_case, [1], Rental(card="small", hours=1e-9), provider)
    assert provider.ended == ["pod-small"]


def test_a_fit_that_fails_on_the_pod_ends_it_and_shows_its_log(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    run = provider.run

    def break_the_fit(pod: str, command: str) -> str:
        return run(pod, command.replace("--seed 1", "--seed 1 --no-such-option"))

    monkeypatch.setattr(provider, "run", break_the_fit)
    with pytest.raises(RemoteFailed, match="seed-1-fit on the pod ended with the code 2"):
        fit_remotely(use_case, [1], _SMALL, provider)
    assert provider.ended == ["pod-small"]


def test_the_run_stops_and_ends_the_pod_when_its_hour_limit_passes_during_a_fit(
    use_case: Path, provider: LocalProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    try_fit(use_case, prepare(use_case))
    # A pause takes no time, and the wall's clock moves on by it.
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda pause: clock.append(clock.pop() + pause))
    monkeypatch.setattr(reconnecting_pod, "_WAIT_SECONDS", 600)
    run = provider.run

    def fit_without_end(pod: str, command: str) -> str:
        return run(pod, "true" if "cat seed-1-fit.code" in command else command)

    monkeypatch.setattr(provider, "run", fit_without_end)
    with pytest.raises(RemoteFailed, match="reached its hour limit"):
        fit_remotely(use_case, [1], _SMALL, provider)
    assert provider.ended == ["pod-small"]
