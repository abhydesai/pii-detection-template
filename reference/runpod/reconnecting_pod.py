"""Works on a pod through connections that may break, until the pod's hour limit."""

import shlex
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from reference.runpod.provider import ConnectionLost, Provider, RemoteFailed

_WAIT_SECONDS = 30  # between two tries to connect, and two looks at a long command
_LOG_LINES = 20  # of a long command that failed, shown in its error


class ReconnectingPod:
    """A pod whose commands and copies are tried again when the connection fails.

    Each is tried until `limit`, the `time.time()` by which the pod has ended itself.
    A command that a broken connection may have cut short is run again, so each one given
    to `run` must give the same result when run twice. A long command goes to
    `run_detached` instead.
    """

    def __init__(self, provider: Provider, pod: str, limit: float) -> None:
        self.provider, self.pod, self.limit = provider, pod, limit

    def run(self, command: str) -> str:
        """Run a short shell command and return its standard output."""
        return self._again(lambda: self.provider.run(self.pod, command))

    def copy_to(self, file: Path, remote: str) -> None:
        """Copy a file to the pod."""
        self._again(lambda: self.provider.copy_to(self.pod, file, remote))

    def copy_from(self, remote: str, file: Path) -> None:
        """Copy a file from the pod."""
        self._again(lambda: self.provider.copy_from(self.pod, remote, file))

    def run_detached(self, name: str, command: str) -> str:
        """Run a long shell command on the pod and return its standard output.

        It runs in the background there, with its output in `<name>.out` and `<name>.log`,
        so it goes on when the connection breaks, and this only looks at it now and then.
        It is started once: the folder `<name>.started` is made first. Its exit code is
        written to `<name>.code` when it ends. A command killed in a way that leaves no
        code, or a start cut off between the folder and the command, is waited for until
        the hour limit.
        """
        inner = f"({command}) > {name}.out 2> {name}.log; echo $? > {name}.code"
        # Only the command started is in the background, with none of the connection's
        # files open, so the connection can end at once.
        detached = f"nohup sh -c {shlex.quote(inner)} < /dev/null > /dev/null 2>&1 &"
        self.run(f"if mkdir {name}.started 2> /dev/null; then {detached} fi")
        with suppress(OSError):  # the terminal may be closed
            print(f"started on the pod: {name}", file=sys.stderr)
        # No code, or one not written yet, is a command still running. Any code but 0 is
        # a failure, as the shell gives it.
        while not (code := self.run(f"cat {name}.code 2> /dev/null; true").strip()):
            self._pause()
        if code != "0":
            log = self.run(f"tail -n {_LOG_LINES} {name}.log")
            raise RemoteFailed(f"{name} on the pod ended with the code {code}:\n{log}")
        return self.run(f"cat {name}.out")

    def _again[T](self, call: Callable[[], T]) -> T:
        """Return what the call returns, trying again after a lost connection."""
        while True:
            try:
                return call()
            except ConnectionLost as error:
                if time.time() >= self.limit:
                    raise RemoteFailed(
                        f"the pod {self.pod} could not be reached before its hour limit:"
                        f" {error}"
                    ) from error
                with suppress(OSError):
                    print(f"connecting again after: {error}", file=sys.stderr)
                self._pause()

    def _pause(self) -> None:
        """Wait before the next try, or raise once the pod's hour limit has passed."""
        if time.time() >= self.limit:
            raise RemoteFailed(f"the pod {self.pod} reached its hour limit")
        time.sleep(_WAIT_SECONDS)
