"""A run folder says what the run was, and a second run gets its own."""

import json
from datetime import datetime
from pathlib import Path

from token_classification.run_folder import create_run_folder, find_run_folders

NOW = datetime(2026, 12, 20, 9, 5, 7)


def test_a_run_folder_holds_the_settings_and_what_the_run_was(tmp_path: Path) -> None:
    (tmp_path / "settings.yaml").write_text("name: toy  # as it is written\n", "utf-8")
    arguments = {"use_case": tmp_path, "trial": True}

    folder = create_run_folder(
        tmp_path, "fit", "toy", arguments, [tmp_path / "runs" / "prepare"], 3, NOW
    )

    assert folder == tmp_path / "runs" / "fit" / "2026-12-20-090507-toy"
    settings = (folder / "settings.yaml").read_text("utf-8")
    assert settings == "name: toy  # as it is written\n"
    run = json.loads((folder / "run.json").read_text("utf-8"))
    assert (run["command"], run["seed"]) == ("fit", 3)
    assert run["arguments"] == {"use_case": str(tmp_path), "trial": True}
    assert run["read_from"] == [str(tmp_path / "runs" / "prepare")]
    assert "git_commit" in run
    assert "pytest" in run["packages"]


def test_two_runs_in_one_second_get_a_folder_each(tmp_path: Path) -> None:
    (tmp_path / "settings.yaml").write_text("name: toy\n", "utf-8")
    first = create_run_folder(tmp_path, "fit", "toy", {}, now=NOW)
    (first / "result.txt").write_text("kept", "utf-8")

    second = create_run_folder(tmp_path, "fit", "toy", {}, now=NOW)

    assert second.name == "2026-12-20-090507-toy-2"
    assert (first / "result.txt").read_text("utf-8") == "kept"


def test_the_run_folders_of_some_files_are_found_once_each(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text("{}", "utf-8")
    (run / "test.jsonl").write_text("", "utf-8")
    (tmp_path / "link.jsonl").symlink_to(run / "test.jsonl")

    paths = [run / "test.jsonl", tmp_path / "link.jsonl", run / ".." / "run", None]
    assert find_run_folders(paths) == [run]
    assert find_run_folders([tmp_path / "new.jsonl"]) == []
