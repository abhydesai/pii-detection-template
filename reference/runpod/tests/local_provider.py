"""A provider whose pods are folders on this machine, for the tests."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from reference.runpod.provider import ConnectionLost, RemoteFailed, Rental

# Runs `uv run ... python ...` with the Python of the tests, and installs nothing. The
# check of the GPU, the one `python -c`, passes.
_UV = f"""#!/bin/sh
[ "$1" = sync ] && exit 0
while [ "$1" != python ]; do shift; done
shift
[ "$1" = -c ] && exit 0
exec "{sys.executable}" "$@"
"""


class LocalProvider:
    """Makes a folder for a pod, and runs the commands in it."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.commands: list[str] = []
        self.ended: list[str] = []
        # A command or a copied file that holds one of these runs or is copied, then
        # loses its connection, once each.
        self.lose_after: list[str] = []
        self.unreachable = False
        self.bin = folder / "bin"
        self.bin.mkdir(parents=True)
        (self.bin / "uv").write_text(_UV, "utf-8")
        (self.bin / "uv").chmod(0o755)

    def create(self, rental: Rental) -> str:
        pod = f"pod-{rental.card}"
        (self.folder / pod).mkdir()
        return pod

    def run(self, pod: str, command: str) -> str:
        self.reach()
        self.commands.append(command)
        done = subprocess.run(
            command,
            check=False,
            shell=True,
            cwd=self.folder / pod,
            env={**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}"},
            capture_output=True,
            text=True,
        )
        self.lose_after_holding(command)
        if done.returncode:
            raise RemoteFailed(f"{command} failed: {done.stderr}")
        return done.stdout

    def copy_to(self, pod: str, file: Path, remote: str) -> None:
        self.reach()
        shutil.copyfile(file, self.folder / pod / remote)
        self.lose_after_holding(remote)

    def copy_from(self, pod: str, remote: str, file: Path) -> None:
        self.reach()
        shutil.copyfile(self.folder / pod / remote, file)
        self.lose_after_holding(remote)

    def end(self, pod: str) -> None:
        self.ended.append(pod)
        shutil.rmtree(self.folder / pod, ignore_errors=True)

    def lose_after_holding(self, what: str) -> None:
        for part in self.lose_after:
            if part in what:
                self.lose_after.remove(part)
                raise ConnectionLost(f"lost after {what}")

    def reach(self) -> None:
        if self.unreachable:
            raise ConnectionLost("the pod cannot be reached")
