"""Downloads a dataset's file, checks its hash and unpacks it."""

import hashlib
import http.client
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from token_classification.use_case import DatasetSettings

_TIMEOUT_SECONDS = 60  # without an answer, not for the whole download


class DownloadFailed(RuntimeError):
    """A dataset whose files are not there, with what to do about it."""


def get_dataset_folder(dataset: DatasetSettings, data_folder: Path) -> Path:
    """Return the folder of the dataset's files, downloading them when it is missing.

    The downloaded file stays in the folder, and a `.zip` is also unpacked there. Its hash
    is checked on every call, so a new `sha256` in the settings is not missed.

    This covers a download that fails, a file that is not the expected one and files that
    are not there. It does not try to cover every possible URL, archive or edit by hand.
    """
    folder = data_folder / dataset.name
    if dataset.source is None or dataset.sha256 is None:
        if not folder.is_dir():
            raise DownloadFailed(
                f"dataset {dataset.name} has no source; put its files into {folder}"
            )
        return folder
    name = PurePosixPath(unquote(urlsplit(dataset.source).path)).name or "download"
    if not folder.exists():
        _download(dataset.source, dataset.sha256, folder, name)
    elif (
        not (folder / name).is_file() or _sha256(folder / name) != dataset.sha256.lower()
    ):
        raise DownloadFailed(
            f"{folder} does not hold {name} with the sha256 of the settings; "
            "delete the folder to download it again"
        )
    return folder


def _download(source: str, sha256: str, folder: Path, name: str) -> None:
    """Make the folder in one move at the end, so a failure leaves no part of it."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temporary:
        unfinished = Path(temporary) / "files"
        unfinished.mkdir()
        file = unfinished / name
        try:
            with (
                urllib.request.urlopen(source, timeout=_TIMEOUT_SECONDS) as response,
                file.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise DownloadFailed(f"{source} could not be downloaded: {error}") from error
        if (found := _sha256(file)) != sha256.lower():
            raise DownloadFailed(
                f"{source} has the sha256 {found}, not {sha256}; "
                "the download may be incomplete, or the file has changed"
            )
        if file.suffix == ".zip":
            with zipfile.ZipFile(file) as archive:
                archive.extractall(unfinished)
        unfinished.rename(folder)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
