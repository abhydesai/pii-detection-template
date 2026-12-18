"""What the remote fit needs from a company that rents out computers with a GPU."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from token_classification.use_case import InvalidSettings


class RemoteFailed(RuntimeError):
    """A pod that could not be made, a command that failed on it, or a bad copy."""


class ConnectionLost(RemoteFailed):
    """The pod could not be reached, or the connection broke. A command may have run."""


@dataclass(frozen=True)
class Rental:
    """The computer a remote fit rents."""

    card: str  # as the provider names it
    hours: float  # after which the pod ends itself, whatever it is doing

    def __post_init__(self) -> None:
        """Refuse a card or hours that nothing could be rented with."""
        if not self.card.strip():
            raise InvalidSettings("the card must have a name")
        if not 0 < self.hours < math.inf:
            raise InvalidSettings("the hours must be a number above 0")


class Provider(Protocol):
    """Rents a computer, here called a pod, and works on it.

    A pod has `git`, `tar`, `sha256sum` and `uv`. Paths on it are relative to one folder,
    which is empty at the start and is where commands run.
    """

    def create(self, rental: Rental) -> str:
        """Start a pod that ends itself after the rental's hours, and return its id.

        When this fails or is interrupted, it leaves no pod behind.
        """
        ...

    def run(self, pod: str, command: str) -> str:
        """Run a shell command to its end and return its standard output alone.

        A command that fails raises `RemoteFailed`, and a connection that fails, here and
        in the copies, `ConnectionLost`. A command started in the background with its
        output in files goes on when the connection breaks.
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
