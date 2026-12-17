"""Creates the folder a command writes its results into, with what the run was."""

import json
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

from token_classification.use_case import REPO_ROOT


def create_run_folder(
    use_case_folder: Path,
    command: str,
    name: str,
    arguments: Mapping[str, Any],
    read_from: Sequence[Path] = (),
    seed: int | None = None,
    now: datetime | None = None,
    commit: str | None = None,
) -> Path:
    """Create `runs/<command>/<date>-<time>-<name>/` with its settings and `run.json`.

    The commit recorded is the repo's present one when none is given.
    """
    stamp = (now or datetime.now()).strftime("%Y-%m-%d-%H%M%S")
    folder = _create_new(use_case_folder / "runs" / command, f"{stamp}-{name}")
    shutil.copyfile(use_case_folder / "settings.yaml", folder / "settings.yaml")
    run = {
        "command": command,
        "arguments": dict(arguments),
        "git_commit": commit or git_commit(),
        "seed": seed,
        "packages": {item.name: item.version for item in distributions()},
        "read_from": [str(path) for path in read_from],
    }
    text = json.dumps(run, indent=2, default=str) + "\n"
    (folder / "run.json").write_text(text, "utf-8")
    return folder


def find_run_folders(paths: Iterable[Path | None]) -> list[Path]:
    """Return the run folders among the paths, or that hold them, each one once.

    Only a path and the folder it is directly in are looked at, since a command writes the
    files another one reads at the top of its run folder.
    """
    found = {
        folder: None
        for path in paths
        if path is not None
        for folder in (path.resolve(), path.resolve().parent)
        if (folder / "run.json").is_file()
    }
    return list(found)


def _create_new(parent: Path, name: str) -> Path:
    """Create a folder that did not exist, numbering the later ones of one second.

    This covers a name that is taken. It does not try to cover every way a folder can
    fail to be made, such as a full disk, whose error is passed on as it is.
    """
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        folder = parent / (name if number == 1 else f"{name}-{number}")
        try:
            folder.mkdir()
        except FileExistsError:
            number += 1
        else:
            return folder


def git_commit() -> str | None:
    """Return the commit the code is at, or `None` in a copy that is not a git repo.

    This covers no git and no repo, the two usual ways it fails, and not every other.
    """
    command = ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()
