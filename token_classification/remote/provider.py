"""What the remote fit needs from a company that rents out computers with a GPU."""

from pathlib import Path
from typing import Protocol

from token_classification.use_case import RemoteSettings


class RemoteFailed(RuntimeError):
    """A pod that could not be made, a command that failed on it, or a bad copy."""


class Provider(Protocol):
    """Rents a computer, here called a pod, and works on it.

    A pod has `git`, `tar`, `sha256sum` and `uv`. Paths on it are relative to one folder,
    which is empty at the start and is where commands run.
    """

    def create(self, settings: RemoteSettings) -> str:
        """Start a pod that ends itself after the settings' hours, and return its id.

        When this fails or is interrupted, it leaves no pod behind.
        """
        ...

    def run(self, pod: str, command: str) -> str:
        """Run a shell command to its end and return its standard output alone.

        A command that fails raises `RemoteFailed`.
        """
        ...

    def copy_to(self, pod: str, file: Path, remote: str) -> None:
        """Copy a file to the pod."""
        ...

    def copy_from(self, pod: str, remote: str, file: Path) -> None:
        """Copy a file from the pod."""
        ...

    def end(self, pod: str) -> None:
        """End the pod. One that is already gone is not an error."""
        ...
