"""A provider whose pods are folders on this machine, for the tests."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from token_classification.remote.provider import RemoteFailed
from token_classification.use_case import RemoteSettings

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
        self.bin = folder / "bin"
        self.bin.mkdir(parents=True)
        (self.bin / "uv").write_text(_UV, "utf-8")
        (self.bin / "uv").chmod(0o755)

    def create(self, settings: RemoteSettings) -> str:
        pod = f"pod-{settings.card}"
        (self.folder / pod).mkdir()
        return pod

    def run(self, pod: str, command: str) -> str:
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
        if done.returncode:
            raise RemoteFailed(f"{command} failed: {done.stderr}")
        return done.stdout

    def copy_to(self, pod: str, file: Path, remote: str) -> None:
        shutil.copyfile(file, self.folder / pod / remote)

    def copy_from(self, pod: str, remote: str, file: Path) -> None:
        shutil.copyfile(self.folder / pod / remote, file)

    def end(self, pod: str) -> None:
        self.ended.append(pod)
        shutil.rmtree(self.folder / pod, ignore_errors=True)
