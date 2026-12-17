"""Fixtures of several test files: a copy of the toy use case, and a run on the CPU."""

import shutil
from pathlib import Path

import pytest


@pytest.fixture
def toy(tmp_path: Path) -> Path:
    """Return a copy of the toy use case, which a command can write run folders into."""
    source = Path(__file__).parent / "use_cases" / "toy"
    return Path(shutil.copytree(source, tmp_path / "toy"))


@pytest.fixture
def on_a_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Train on the CPU on every machine, so the numbers do not depend on its card."""
    import torch
    from transformers import training_args

    monkeypatch.setattr(training_args, "is_torch_mps_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
