"""A copy of the toy use case, for the tests that run a command on it."""

import shutil
from pathlib import Path

import pytest


@pytest.fixture
def toy(tmp_path: Path) -> Path:
    """Return a copy of the toy use case, which a command can write run folders into."""
    source = Path(__file__).parent / "use_cases" / "toy"
    return Path(shutil.copytree(source, tmp_path / "toy"))
