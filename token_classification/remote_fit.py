"""Fits a use case's predictor on a rented GPU, once per seed, and scores each fit."""

import csv
import hashlib
import json
import shlex
import statistics
import subprocess
import tarfile
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from token_classification.remote.provider import Provider, RemoteFailed
from token_classification.run_folder import create_run_folder, git_commit
from token_classification.use_case import REPO_ROOT, InvalidSettings, load_use_case

_PREPARED = "prepared"  # the prepare run, on the pod
_TEST_RECORDS = f"../{_PREPARED}/test.jsonl"  # from the repo, on the pod


def fit_remotely(use_case_folder: Path, seeds: Sequence[int], provider: Provider) -> Path:
    """Fit, predict and evaluate on a pod for each seed, and return the run folder.

    The run folder gets `seed-<seed>/` with the three run folders of each seed, copied
    back as soon as the seed is done, and `seeds.csv` with the scores so far. The pod is
    ended when this returns, fails or is interrupted.
    """
    if not seeds or len(set(seeds)) < len(seeds) or min(seeds) < 0:
        raise InvalidSettings("seeds must hold at least one, each once and none below 0")
    use_case = load_use_case(use_case_folder)
    if use_case.remote is None:
        raise InvalidSettings("remote is not set, so there is no card to rent")
    in_repo = _path_in_repo(use_case_folder)
    trial, prepare_run = _find_trial(use_case_folder, _committed())
    run_folder = create_run_folder(
        use_case_folder,
        "remote-fit",
        use_case.name,
        {"use_case": use_case_folder, "seeds": list(seeds)},
        [trial, prepare_run],
    )
    pod = provider.create(use_case.remote)
    try:
        _copy_inputs(provider, pod, prepare_run)
        for seed in seeds:
            _fit_seed(provider, pod, in_repo, seed)
            _copy_back(provider, pod, f"seed-{seed}", run_folder)
            _write_table(run_folder, seeds)
    finally:
        provider.end(pod)
    return run_folder


def _path_in_repo(use_case_folder: Path) -> str:
    folder, root = use_case_folder.resolve(), REPO_ROOT.resolve()
    if not folder.is_relative_to(root):
        raise InvalidSettings(f"{use_case_folder} is not in the repo, which is copied")
    return folder.relative_to(root).as_posix()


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

    This covers no such trial and a prepare run that is gone. It trusts the files in a
    run folder to be as the commands wrote them.
    """
    for result in sorted(use_case_folder.glob("runs/trial/*/trial.json"), reverse=True):
        run = json.loads((result.parent / "run.json").read_text("utf-8"))
        if run["git_commit"] != commit:
            continue
        for folder in map(Path, run["read_from"]):
            if (folder / "test.jsonl").is_file():
                return result.parent.resolve(), folder
        raise InvalidSettings(f"the prepare run of the trial {result.parent} is gone")
    raise InvalidSettings(f"no trial of this use case has passed at the commit {commit}")


def _copy_inputs(provider: Provider, pod: str, prepare_run: Path) -> None:
    """Put the repo at its commit and the prepare run on the pod, and install."""
    with tempfile.TemporaryDirectory() as folder:
        bundle, archive = Path(folder) / "repo.bundle", Path(folder) / "prepared.tar"
        _git("bundle", "create", "--quiet", str(bundle), "HEAD")
        with tarfile.open(archive, "w") as tar:
            tar.add(prepare_run, arcname=_PREPARED)
        provider.copy_to(pod, bundle, bundle.name)
        provider.copy_to(pod, archive, archive.name)
    # A repo with its commit, not only its files, so each run there records the commit.
    provider.run(
        pod,
        f"tar -xf {archive.name} && git init --quiet repo && cd repo"
        f" && git fetch --quiet ../{bundle.name} HEAD"
        " && git checkout --quiet --detach FETCH_HEAD"
        " && uv sync --frozen --no-dev --group train",
    )


def _fit_seed(provider: Provider, pod: str, use_case: str, seed: int) -> None:
    """Fit, predict the test records and score them, and gather the three run folders."""

    def run(command: str, *options: str) -> str:
        line = shlex.join([command, "--use-case", use_case, *options])
        printed = provider.run(
            pod, f"cd repo && uv run --no-sync python -m token_classification {line}"
        )
        return printed.splitlines()[-1]  # each command ends by printing its run folder

    fit = run("fit", "--prepare-run", f"../{_PREPARED}", "--seed", str(seed))
    predict = run("predict", "--records", _TEST_RECORDS, "--fit-run", fit)
    predictions = f"{predict}/predictions.jsonl"
    scores = run("evaluate", "--records", _TEST_RECORDS, "--predictions", predictions)
    moves = "".join(
        f" && mv {shlex.quote(f'repo/{folder}')} seed-{seed}/{name}"
        for name, folder in (("fit", fit), ("predict", predict), ("evaluate", scores))
    )
    provider.run(pod, f"mkdir seed-{seed}{moves}")


def _copy_back(provider: Provider, pod: str, name: str, run_folder: Path) -> None:
    """Copy a folder of the pod into the run folder, checked against its hash there."""
    archive = run_folder / f"{name}.tar"
    printed = provider.run(
        pod, f"tar -cf {archive.name} {name} && sha256sum {archive.name}"
    )
    provider.copy_from(pod, archive.name, archive)
    with archive.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != printed.split()[0]:
        raise RemoteFailed(f"the copy of {name} is not the same as on the pod")
    with tarfile.open(archive) as tar:
        tar.extractall(run_folder, filter="data")
    archive.unlink()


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
    command = ["git", "-C", str(REPO_ROOT), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout
