"""Rents a pod at RunPod through its HTTP API, and works on it through `ssh`."""

import http.client
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from token_classification.remote.provider import RemoteFailed
from token_classification.use_case import RemoteSettings

_API = "https://api.runpod.io/v2"
_IMAGE = "ghcr.io/astral-sh/uv:0.12.6-python3.12-trixie"  # it has git, tar and uv
_CUDA = "13.0"  # the host's lowest, for the CUDA 13 that `torch` in `uv.lock` brings
_DISK_GB = 60
_FOLDER = "/work"  # on the pod, where commands run
_TIMEOUT_SECONDS = 60  # for one answer of the API
_POLL_SECONDS = 5
_POLLS = 240  # a pod that cannot be reached after that is given up
_TRIES_TO_END = 5

# The time limit does not wait for the setup, so a setup that hangs does not outlast it.
_START = f"""(
mkdir -p {_FOLDER} ~/.ssh && chmod 700 ~/.ssh
echo "$PUBLIC_KEY" > ~/.ssh/authorized_keys
apt-get update && apt-get install --yes openssh-server && service ssh start
) & sleep %d"""


class RunPod:
    """Pods at RunPod, reached with an ssh key that is made for this object alone.

    This covers the usual ways the API and `ssh` fail, with a `RemoteFailed` that says
    which one. It does not try to cover every answer the API could give.
    """

    def __init__(self, key: str) -> None:
        self._key = key
        self._folder = tempfile.TemporaryDirectory()  # deleted with this object
        self._ssh_key = Path(self._folder.name) / "key"
        self._addresses: dict[str, tuple[str, int]] = {}
        keygen = ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "remote-fit"]
        subprocess.run([*keygen, "-f", str(self._ssh_key)], check=True)

    def create(self, settings: RemoteSettings) -> str:
        """Start a pod that ends itself after the settings' hours, and return its id."""
        name = f"remote-fit-{uuid.uuid4().hex}"
        body = {
            "name": name,
            "image": _IMAGE,
            "gpu": {"id": settings.card, "count": 1, "minCudaVersion": _CUDA},
            "disk": _DISK_GB,
            "ports": ["22/tcp"],
            "env": {"PUBLIC_KEY": self._ssh_key.with_suffix(".pub").read_text("utf-8")},
            "entrypoint": ["bash", "-c"],
            "cmd": [_START % round(settings.hours * 3600)],
            # The pod is deleted when its start command ends, not stopped or restarted.
            "restarts": {"policy": "NEVER", "terminateOnExit": True},
        }
        try:
            pod = self._call("POST", "/pods", body)["id"]
            self._wait(pod)
        except BaseException:
            self._end_named(name)
            raise
        return pod

    def run(self, pod: str, command: str) -> str:
        """Run a shell command to its end and return its standard output alone.

        What it writes to standard error is shown as it comes.
        """
        host, port = self._addresses[pod]
        line = f"cd {_FOLDER} && {command}"
        return self._ssh("ssh", "-p", str(port), f"root@{host}", line)

    def copy_to(self, pod: str, file: Path, remote: str) -> None:
        """Copy a file to the pod."""
        host, port = self._addresses[pod]
        self._ssh("scp", "-P", str(port), str(file), f"root@{host}:{_FOLDER}/{remote}")

    def copy_from(self, pod: str, remote: str, file: Path) -> None:
        """Copy a file from the pod."""
        host, port = self._addresses[pod]
        self._ssh("scp", "-P", str(port), f"root@{host}:{_FOLDER}/{remote}", str(file))

    def end(self, pod: str) -> None:
        """Delete the pod. One that is already gone is not an error."""
        for attempt in range(1, _TRIES_TO_END + 1):
            try:
                self._call("DELETE", f"/pods/{pod}")
                return
            except RemoteFailed as error:
                if getattr(error.__cause__, "code", None) == 404:
                    return
                if attempt == _TRIES_TO_END:
                    raise RemoteFailed(
                        f"the pod {pod} may still run, so end it at RunPod: {error}"
                    ) from error
                time.sleep(_POLL_SECONDS)

    def _end_named(self, name: str) -> None:
        """End the pod of a creation that failed, whose id may never have arrived.

        When that fails too, this says so and leaves the first error to be raised.
        """
        try:
            for pod in self._call("GET", "/pods")["pods"]:
                if pod["name"] == name:
                    self.end(pod["id"])
        except RemoteFailed as error:
            print(
                f"a pod named {name} may still run, so end it at RunPod: {error}",
                file=sys.stderr,
            )

    def _wait(self, pod: str) -> None:
        """Wait until the pod answers on ssh, and keep its address."""
        for _ in range(_POLLS):
            found = self._call("GET", f"/pods/{pod}")
            if found["status"] in ("EXITED", "ERROR", "TERMINATED"):
                raise RemoteFailed(f"the pod {pod} did not start: {found['status']}")
            direct = found["ssh"]["direct"]
            if found["status"] == "RUNNING" and direct:
                self._addresses[pod] = (direct["host"], direct["port"])
                if self._answers(pod):
                    return
            time.sleep(_POLL_SECONDS)
        raise RemoteFailed(f"the pod {pod} could not be reached in time")

    def _answers(self, pod: str) -> bool:
        host, port = self._addresses[pod]
        try:
            # What `ssh` says is hidden: it is refused until the setup is done.
            self._ssh("ssh", "-q", "-p", str(port), f"root@{host}", "true")
        except RemoteFailed:
            return False
        return True

    def _ssh(self, program: str, *arguments: str) -> str:
        """Run `ssh` or `scp` with the key, and none of the user's own ssh settings."""
        options = {
            "IdentitiesOnly": "yes",
            "BatchMode": "yes",
            "StrictHostKeyChecking": "accept-new",  # the pod makes its key as it starts
            "UserKnownHostsFile": Path(self._folder.name) / "known_hosts",
            "ConnectTimeout": 20,
            "ServerAliveInterval": 30,  # ten unanswered: the connection is lost
            "ServerAliveCountMax": 10,
        }
        done = subprocess.run(
            [
                *(program, "-F", "none", "-i", str(self._ssh_key)),
                *(f"-o{name}={value}" for name, value in options.items()),
                *arguments,
            ],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
        )
        if done.returncode:
            what = f"{program} ended with the code {done.returncode}"
            raise RemoteFailed(f"{what}: {arguments[-1]}")
        return done.stdout

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        """Return the API's answer. The key is in a header, and in no message."""
        request = urllib.request.Request(
            _API + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        # Unredirected: an address the API points to does not get the key.
        request.add_unredirected_header("Authorization", f"Bearer {self._key}")
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
                return json.loads(response.read() or "null")
        except urllib.error.HTTPError as error:
            answer = error.read().decode(errors="replace")[:1000]
            raise RemoteFailed(
                f"RunPod refused {method} {path} with {error.code}: {answer}"
            ) from error
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise RemoteFailed(
                f"RunPod did not answer {method} {path}: {error}"
            ) from error
