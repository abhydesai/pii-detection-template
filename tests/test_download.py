"""A dataset's folder holds the file the settings name, or is not there at all."""

import hashlib
import http.client
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from token_classification.download import DownloadFailed, get_dataset_folder
from token_classification.use_case import DatasetSettings


@pytest.fixture
def dataset(tmp_path: Path) -> DatasetSettings:
    """Return a dataset whose source is a zip on this machine, so none needs a server."""
    archive = tmp_path / "people 1.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("inside/train.txt", "Ann lives in Oslo.")
    return DatasetSettings(
        name="people",
        reader="reader.py:read",
        licence="Invented",
        split="official",
        label_map={},
        source=archive.as_uri(),
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    )


def test_a_hash_in_capitals_matches(dataset: DatasetSettings, tmp_path: Path) -> None:
    assert dataset.sha256 is not None
    capitals = replace(dataset, sha256=dataset.sha256.upper())
    folder = get_dataset_folder(capitals, tmp_path / "data")
    assert get_dataset_folder(capitals, tmp_path / "data") == folder


def test_a_download_that_is_cut_off_is_named(
    dataset: DatasetSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cut_off(*_: object, **__: object) -> None:
        raise http.client.IncompleteRead(b"half")

    monkeypatch.setattr("urllib.request.urlopen", cut_off)
    with pytest.raises(DownloadFailed, match="could not be downloaded"):
        get_dataset_folder(dataset, tmp_path / "data")


def test_a_zip_is_downloaded_once_and_unpacked(
    dataset: DatasetSettings, tmp_path: Path
) -> None:
    folder = get_dataset_folder(dataset, tmp_path / "data")
    assert folder == tmp_path / "data" / "people"
    assert (folder / "inside" / "train.txt").read_text("utf-8") == "Ann lives in Oslo."

    (tmp_path / "people 1.zip").unlink()
    assert get_dataset_folder(dataset, tmp_path / "data") == folder


def test_a_download_with_another_hash_is_refused_and_leaves_nothing(
    dataset: DatasetSettings, tmp_path: Path
) -> None:
    with pytest.raises(DownloadFailed, match=f"not {'0' * 64}"):
        get_dataset_folder(replace(dataset, sha256="0" * 64), tmp_path / "data")
    assert list((tmp_path / "data").iterdir()) == []


def test_a_source_that_cannot_be_reached_is_named_and_leaves_nothing(
    dataset: DatasetSettings, tmp_path: Path
) -> None:
    (tmp_path / "people 1.zip").unlink()
    with pytest.raises(DownloadFailed, match="people%201.zip could not be downloaded"):
        get_dataset_folder(dataset, tmp_path / "data")
    assert list((tmp_path / "data").iterdir()) == []


def test_files_of_an_earlier_hash_are_not_used(
    dataset: DatasetSettings, tmp_path: Path
) -> None:
    get_dataset_folder(dataset, tmp_path / "data")
    with pytest.raises(DownloadFailed, match="delete the folder"):
        get_dataset_folder(replace(dataset, sha256="0" * 64), tmp_path / "data")


def test_a_dataset_with_no_source_needs_its_files_in_place(
    dataset: DatasetSettings, tmp_path: Path
) -> None:
    by_hand = replace(dataset, source=None, sha256=None)
    with pytest.raises(DownloadFailed, match="put its files into"):
        get_dataset_folder(by_hand, tmp_path)
    (tmp_path / "people").mkdir()
    assert get_dataset_folder(by_hand, tmp_path) == tmp_path / "people"
