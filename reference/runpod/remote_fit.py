"""Fits a use case's predictor on a rented GPU, once per seed, and scores each fit."""

import argparse
import csv
import hashlib
import json
import os
import shlex
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any

from reference.runpod.provider import Provider, RemoteFailed, Rental
from reference.runpod.reconnecting_pod import ReconnectingPod
from reference.runpod.runpod import RunPod
from reference.runpod.stop_signals import exit_on_stop_signals, stop_signals_ignored
from token_classification.command_line import run_and_print
from token_classification.fit import read_part
from token_classification.run_folder import create_run_folder, git_commit
from token_classification.use_case import REPO_ROOT, InvalidSettings, load_use_case

_PREPARED = "prepared"  # the prepare run, on the pod
_TEST_RECORDS = f"../{_PREPARED}/test.jsonl"  # from the repo, on the pod
_COPIES = 3


def fit_remotely(
    use_case_folder: Path, seeds: Sequence[int], rental: Rental, provider: Provider
) -> Path:
    """Fit, predict and evaluate on a pod for each seed, and return the run folder.

    The run folder gets `seed-<seed>/` with the three run folders of each seed, each one
    copied back as soon as it is made, and `seeds.csv` with the scores so far. The pod is
    ended when this returns, fails or is interrupted. A broken connection alone is not a
    failure: the commands go on on the pod, and this connects again until the pod's hour
    limit.
    """
    if not seeds or len(set(seeds)) < len(seeds) or min(seeds) < 0:
        raise InvalidSettings("seeds must hold at least one, each once and none below 0")
    use_case = load_use_case(use_case_folder)
    with tempfile.TemporaryDirectory() as folder:
        # The commit is taken once, here, so a commit made during the run changes nothing.
        # This does not cover one made in the moment of these checks. The pod then refuses
        # a bundle without the commit, or the settings kept here are the newer ones.
        commit, bundle = _committed(), Path(folder) / "repo.bundle"
        _git("bundle", "create", "--quiet", str(bundle), "HEAD")
        in_repo = _path_in_repo(use_case_folder)
        trial, prepare_run = _find_trial(use_case_folder, commit)
        read_part(prepare_run, "test", use_case)  # else a fault shows after the fit
        run_folder = create_run_folder(
            use_case_folder,
            "remote-fit",
            use_case.name,
            {"use_case": use_case_folder, "seeds": list(seeds), **asdict(rental)},
            [trial, prepare_run],
            commit=commit,
        )
        pod = provider.create(rental)
        try:
            # To end it by hand if all else fails.
            print(f"the pod is {pod}", file=sys.stderr)
            # The pod's own limit started before this, so it ends first. The clock is the
            # wall's, which goes on while this machine sleeps.
            limit = time.time() + rental.hours * 3600
            on_pod = ReconnectingPod(provider, pod, limit)
            _copy_inputs(on_pod, commit, bundle, prepare_run)
            for seed in seeds:
                _fit_seed(on_pod, in_repo, seed, run_folder / f"seed-{seed}")
                _write_table(run_folder, seeds)
        finally:
            _end(provider, pod)
    return run_folder


def _end(provider: Provider, pod: str) -> None:
    """End the pod. When that fails after another error, print it and keep the first.

    A print fails once the terminal is closed, which changes nothing here.
    """
    earlier = sys.exception()
    with stop_signals_ignored():
        with suppress(OSError):
            print(f"ending the pod {pod}", file=sys.stderr)
        try:
            provider.end(pod)
        except RemoteFailed as error:
            if earlier is None:
                raise
            with suppress(OSError):
                print(f"error: {error}", file=sys.stderr)


def _path_in_repo(use_case_folder: Path) -> str:
    """Return the folder's path from the repo's root, refusing one git does not have.

    This covers a folder elsewhere and one git ignores. It does not check that git has
    every file the use case reads.
    """
    folder, root = use_case_folder.resolve(), REPO_ROOT.resolve()
    if not folder.is_relative_to(root):
        raise InvalidSettings(f"{use_case_folder} is not in the repo, which is copied")
    path = folder.relative_to(root).as_posix()
    if not _git("ls-files", f"{path}/settings.yaml"):
        raise InvalidSettings(f"{use_case_folder} is not in git, so it is not copied")
    return path


def _committed() -> str:
    """Return the repo's commit, refusing files that differ from it.

    The pod gets the commit, so a change that is not in it would be missing there.
    """
    commit = git_commit()
    if commit is None:
        raise InvalidSettings(f"{REPO_ROOT} is not a git repo with a commit")
    if _git("status", "--porcelain"):
        raise InvalidSettings("the repo has changes that are not committed")
    return commit


def _find_trial(use_case_folder: Path, commit: str) -> tuple[Path, Path]:
    """Return the newest trial that passed at this commit, and its prepare run.

    A trial of other settings is passed over, since they were changed without a commit.
    This covers no such trial and a prepare run that is gone. It trusts the files in a
    run folder to be as the commands wrote them.
    """
    settings = (use_case_folder / "settings.yaml").read_bytes()
    for result in sorted(use_case_folder.glob("runs/trial/*/trial.json"), reverse=True):
        run = json.loads((result.parent / "run.json").read_text("utf-8"))
        tried = (result.parent / "settings.yaml").read_bytes()
        if run["git_commit"] != commit or tried != settings:
            continue
        for folder in map(Path, run["read_from"]):
            if (folder / "test.jsonl").is_file():
                return result.parent.resolve(), folder
        raise InvalidSettings(f"the prepare run of the trial {result.parent} is gone")
    raise InvalidSettings(f"no trial of this use case has passed at the commit {commit}")


def _copy_inputs(
    pod: ReconnectingPod, commit: str, bundle: Path, prepare_run: Path
) -> None:
    """Put the repo at the commit and the prepare run on the pod, and install."""
    archive = bundle.with_name("prepared.tar")
    with tarfile.open(archive, "w") as tar:
        tar.add(prepare_run, arcname=_PREPARED)
    pod.copy_to(bundle, bundle.name)
    pod.copy_to(archive, archive.name)
    # A repo with its commit, not only its files, so each run there records the commit.
    pod.run_detached(
        "setup",
        f"tar --no-same-owner -xf {archive.name} && git init --quiet repo && cd repo"
        f" && git fetch --quiet ../{bundle.name} HEAD"
        f" && git checkout --quiet --detach {commit}"
        " && uv sync --frozen --no-dev --group train",
    )
    # Without a GPU that works, the fit would run on the CPU until the time limit.
    check = shlex.quote("import torch; torch.ones(2, device='cuda').sum().item()")
    pod.run(f"cd repo && uv run --no-sync python -c {check}")


def _fit_seed(pod: ReconnectingPod, use_case: str, seed: int, folder: Path) -> None:
    """Fit, predict the test records and score them, copying each run folder back."""

    def run(command: str, *options: str) -> str:
        line = shlex.join([command, "--use-case", use_case, *options])
        printed = pod.run_detached(
            f"seed-{seed}-{command}",
            f"cd repo && uv run --no-sync python -m token_classification {line}",
        )
        made = printed.splitlines()[-1]  # each command ends by printing its run folder
        _copy_back(pod, f"repo/{made}", folder / command)
        return made

    fit = run("fit", "--prepare-run", f"../{_PREPARED}", "--seed", str(seed))
    predict = run("predict", "--records", _TEST_RECORDS, "--fit-run", fit)
    predictions = f"{predict}/predictions.jsonl"
    run("evaluate", "--records", _TEST_RECORDS, "--predictions", predictions)


def _copy_back(pod: ReconnectingPod, remote: str, folder: Path) -> None:
    """Copy a folder of the pod, checked against its hash there.

    A copy that is cut short or fails is made again, up to three times in all, since the
    pod has the only other one. A lost connection is tried again until the hour limit.
    """
    folder.mkdir(parents=True)
    archive = folder.with_suffix(".tar")
    pack = f"tar -cf {archive.name} -C {shlex.quote(remote)} ."
    expected = pod.run(f"{pack} && sha256sum {archive.name}").split()[0]
    for attempt in range(1, _COPIES + 1):
        try:
            pod.copy_from(archive.name, archive)
            with archive.open("rb") as file:
                found = hashlib.file_digest(file, "sha256").hexdigest()
            if found == expected:
                break
            raise RemoteFailed(f"the copy of {remote} is not the same as on the pod")
        except RemoteFailed:
            if attempt == _COPIES:
                raise
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")
    archive.unlink()
    pod.run(f"rm -f {archive.name}")


def _write_table(run_folder: Path, seeds: Sequence[int]) -> None:
    """Write a row per score: each seed's, their mean and their standard deviation.

    Only the seeds that are done have a column. A mean of a score that a seed does not
    have, and the deviation of one seed, are left empty.
    """
    by_seed = {
        seed: dict(_numbers(json.loads(path.read_text("utf-8"))))
        for seed in seeds
        if (path := run_folder / f"seed-{seed}/evaluate/metrics.json").is_file()
    }
    names = dict.fromkeys(name for scores in by_seed.values() for name in scores)
    with (run_folder / "seeds.csv").open("w", encoding="utf-8", newline="") as file:
        table = csv.writer(file)
        seed_columns = [f"seed {seed}" for seed in by_seed]
        table.writerow(["score", *seed_columns, "mean", "standard deviation"])
        for name in names:
            row = [scores.get(name) for scores in by_seed.values()]
            known = [value for value in row if value is not None]
            complete = len(known) == len(row)
            mean = statistics.mean(known) if complete else None
            deviation = statistics.stdev(known) if complete and len(row) > 1 else None
            table.writerow([name, *row, mean, deviation])


def _numbers(metrics: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Return each number of a `metrics.json` by its path, such as `micro.f1`.

    The intervals are left out, since they are about one seed's test records.
    """
    for key, value in metrics.items():
        if isinstance(value, dict):
            if key != "intervals":
                yield from _numbers(value, f"{prefix}{key}.")
        elif value is None or isinstance(value, int | float):
            yield f"{prefix}{key}", value


def _git(*arguments: str) -> str:
    """Run git in the repo. The repo is known to be one, so a failure is not expected."""
    command = ["git", "-C", str(REPO_ROOT), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the fits at RunPod, print their run folder and return the exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m reference.runpod.remote_fit", description=__doc__
    )
    parser.add_argument(
        "--use-case", dest="use_case_folder", type=Path, required=True, metavar="FOLDER"
    )
    parser.add_argument("--seeds", type=_read_seeds, required=True, metavar="1,2,3")
    parser.add_argument(
        "--card", required=True, help="the id in RunPod's list of GPU types"
    )
    parser.add_argument(
        "--hours", type=float, required=True, help="after which the pod ends itself"
    )
    given = vars(parser.parse_args(arguments))
    return run_and_print(_fit_at_runpod, given, mistakes=(RemoteFailed,))


def _read_seeds(text: str) -> list[int]:
    """Return the seeds of `1,2,3`. What else is wrong with them is refused later."""
    try:
        return [int(seed) for seed in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not seeds, as in 1,2,3") from None


def _fit_at_runpod(
    use_case_folder: Path, seeds: Sequence[int], card: str, hours: float
) -> Path:
    rental = Rental(card, hours)
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    # A key that a header cannot hold would be shown by the error about the header.
    if not key or not key.isascii() or not key.isprintable():
        raise InvalidSettings("RUNPOD_API_KEY is not set in the environment, or no key")
    exit_on_stop_signals()
    return fit_remotely(use_case_folder, seeds, rental, RunPod(key))


if __name__ == "__main__":
    sys.exit(main())
