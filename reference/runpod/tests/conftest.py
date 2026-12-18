"""The toy use case in a repo of its own, and a provider whose pods are folders."""

import shutil
import subprocess
from pathlib import Path

import pytest

from reference.runpod import reconnecting_pod, remote_fit
from reference.runpod.tests.local_provider import LocalProvider
from token_classification import run_folder
from token_classification.use_case import REPO_ROOT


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


@pytest.fixture(autouse=True)
def no_long_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Look at a command on a pod again at once, since the tests wait for files."""
    monkeypatch.setattr(reconnecting_pod, "_WAIT_SECONDS", 0.01)
