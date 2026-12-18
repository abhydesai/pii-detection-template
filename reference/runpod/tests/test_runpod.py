"""Pods at RunPod are made, reached and ended, against a made-up API and `ssh`."""

import io
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from reference.runpod import runpod
from reference.runpod.provider import ConnectionLost, RemoteFailed, Rental
from reference.runpod.runpod import RunPod

_KEY = "made-up-key"
_CARD = Rental(card="a card", hours=1.5)

# Both run on this machine: `ssh` its last argument, and `scp` a copy without the host.
_SSH = """#!/bin/sh
echo a warning >&2
for last; do :; done
exec sh -c "$last"
"""
_SCP = """#!/bin/sh
while [ $# -gt 2 ]; do shift; done
exec cp "${1#root@*:}" "${2#root@*:}"
"""
_KEYGEN = """#!/bin/sh
for last; do :; done
echo private > "$last"
echo public > "$last.pub"
"""


class MadeUpApi:
    """Answers as RunPod does, and keeps the pods that are running."""

    def __init__(self) -> None:
        self.pods: dict[str, dict[str, Any]] = {}
        self.requests: list[urllib.request.Request] = []
        self.status = "RUNNING"
        self.fail: dict[str, list[Exception]] = {}  # by method, for its next requests
        self.lose_the_answer: Exception | None = None
        self.hidden_in = 0  # lists that do not show the pods yet

    def open(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(request)
        method = request.get_method()
        if self.fail.get(method):
            raise self.fail[method].pop(0)
        if method == "POST":
            assert isinstance(request.data, bytes)
            pod = json.loads(request.data) | {"id": f"pod{len(self.pods)}"}
            self.pods[pod["id"]] = pod
            if self.lose_the_answer:
                raise self.lose_the_answer
            return io.BytesIO(json.dumps(pod).encode())
        pod_id = request.full_url.removeprefix("https://api.runpod.io/v2/pods")
        if method == "GET" and not pod_id and self.hidden_in:
            self.hidden_in -= 1
            return io.BytesIO(b'{"pods": []}')
        if method == "GET" and not pod_id:
            return io.BytesIO(json.dumps({"pods": list(self.pods.values())}).encode())
        if (pod_id := pod_id.removeprefix("/")) not in self.pods:
            raise http_error(404)
        if method == "DELETE":
            del self.pods[pod_id]
            return io.BytesIO()
        direct = {"host": "203.0.113.5", "port": 30022}
        polls = sum(sent.get_method() == "GET" for sent in self.requests)
        pod = {"status": self.status, "ssh": {"direct": direct if polls > 1 else None}}
        return io.BytesIO(json.dumps(pod).encode())


class BrokenBody(io.BytesIO):
    """The body of an answer whose connection is lost."""

    def read(self, size: int | None = -1) -> bytes:
        raise ConnectionResetError("reset")


def http_error(code: int, body: io.BytesIO | None = None) -> urllib.error.HTTPError:
    body = body or io.BytesIO(f'{{"detail": "why", "sent": "{_KEY}"}}'.encode())
    return urllib.error.HTTPError("https://api.runpod.io", code, "", Message(), body)


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MadeUpApi:
    made_up = MadeUpApi()
    monkeypatch.setattr(urllib.request, "urlopen", made_up.open)
    # A pause takes no time, and the clock moves on by it.
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda pause: clock.append(clock.pop() + pause))
    for name, script in (("ssh", _SSH), ("scp", _SCP), ("ssh-keygen", _KEYGEN)):
        (tmp_path / name).write_text(script, "utf-8")
        (tmp_path / name).chmod(0o755)
    (tmp_path / "work").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setattr(runpod, "_FOLDER", str(tmp_path / "work"))
    return made_up


def test_a_pod_runs_commands_and_copies_files_until_it_is_ended(
    api: MadeUpApi, tmp_path: Path
) -> None:
    provider = RunPod(_KEY)
    pod = provider.create(_CARD)
    sent = tmp_path / "sent.txt"
    sent.write_text("text", "utf-8")
    provider.copy_to(pod, sent, "there.txt")
    assert provider.run(pod, "cat there.txt") == "text"  # and not the warning
    provider.copy_from(pod, "there.txt", tmp_path / "back.txt")
    assert (tmp_path / "back.txt").read_text("utf-8") == "text"
    with pytest.raises(RemoteFailed, match="code 3"):
        provider.run(pod, "exit 3")
    provider.end(pod)
    assert not api.pods
    provider.end(pod)  # it is gone, which is not an error


def test_a_lost_connection_is_told_from_a_command_that_failed(api: MadeUpApi) -> None:
    provider = RunPod(_KEY)
    pod = provider.create(_CARD)
    with pytest.raises(ConnectionLost):
        provider.run(pod, "exit 255")  # what ssh ends with when the connection fails
    with pytest.raises(RemoteFailed) as failed:
        provider.run(pod, "exit 1")
    assert not isinstance(failed.value, ConnectionLost)


def test_a_pod_is_asked_for_that_deletes_itself_after_the_hours(api: MadeUpApi) -> None:
    pod = api.pods[RunPod(_KEY).create(_CARD)]
    assert pod["gpu"]["id"] == "a card"
    assert pod["cmd"][0].endswith(") & sleep 5400")
    assert pod["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert pod["env"] == {"PUBLIC_KEY": "public\n"}


def test_the_key_is_in_no_file(
    api: MadeUpApi, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    provider = RunPod(_KEY)
    pod = provider.create(_CARD)
    provider.run(pod, "echo done > there.txt")
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert {"key.pub", "there.txt"} <= {file.name for file in files}
    assert [file for file in files if _KEY.encode() in file.read_bytes()] == []


def test_an_error_that_is_cut_short_holds_no_part_of_the_key(api: MadeUpApi) -> None:
    body = io.BytesIO(("x" * 995 + _KEY).encode())
    api.fail["POST"] = [http_error(400, body)]
    with pytest.raises(RemoteFailed) as error:
        RunPod(_KEY).create(_CARD)
    assert _KEY[:5] not in str(error.value)


def test_the_key_is_only_in_the_header_that_no_other_address_gets(
    api: MadeUpApi, capfd: pytest.CaptureFixture
) -> None:
    api.fail["GET"] = [http_error(401)]
    with pytest.raises(RemoteFailed) as error:
        RunPod(_KEY).create(_CARD)
    (request, *_) = api.requests
    assert request.unredirected_hdrs == {"Authorization": f"Bearer {_KEY}"}
    assert _KEY not in f"{request.headers} {request.data} {request.full_url}"
    assert _KEY not in f"{error.value} {capfd.readouterr()}"


@pytest.mark.parametrize("status", ["ERROR", "PROVISIONING"])
def test_a_pod_that_does_not_start_is_ended(api: MadeUpApi, status: str) -> None:
    api.status = status
    with pytest.raises(RemoteFailed, match="did not start|could not be reached"):
        RunPod(_KEY).create(_CARD)
    assert not api.pods


def test_a_pod_is_ended_when_the_wait_for_it_is_interrupted(
    api: MadeUpApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(_: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        RunPod(_KEY).create(_CARD)
    assert not api.pods


@pytest.mark.parametrize("lost", [TimeoutError("timed out"), 408])
def test_a_pod_whose_id_never_arrived_is_ended_and_no_other_one(
    lost: Exception | int, api: MadeUpApi
) -> None:
    api.pods["other"] = {"id": "other", "name": "someone's"}
    api.lose_the_answer = http_error(lost) if isinstance(lost, int) else lost
    with pytest.raises(RemoteFailed, match="POST"):
        RunPod(_KEY).create(_CARD)
    assert list(api.pods) == ["other"]
    api.hidden_in = 3
    with pytest.raises(RemoteFailed, match="POST"):
        RunPod(_KEY).create(_CARD)
    assert list(api.pods) == ["other"]


def test_a_pod_is_kept_through_a_short_fault_of_the_api_while_it_starts(
    api: MadeUpApi,
) -> None:
    api.fail["GET"] = [http_error(502), TimeoutError()]
    assert RunPod(_KEY).create(_CARD) in api.pods


def test_no_pod_is_looked_for_when_its_creation_was_refused(
    api: MadeUpApi, capsys: pytest.CaptureFixture
) -> None:
    api.fail["POST"] = [http_error(401)]
    with pytest.raises(RemoteFailed, match="refused POST /pods with 401"):
        RunPod(_KEY).create(_CARD)
    assert len(api.requests) == 1
    assert "may still run" not in capsys.readouterr().err


def test_ending_a_pod_is_tried_again_and_a_failure_names_the_pod(api: MadeUpApi) -> None:
    provider = RunPod(_KEY)
    pod = provider.create(_CARD)
    api.fail["DELETE"] = [http_error(500) for _ in range(5)]
    with pytest.raises(RemoteFailed, match=f"{pod} may still run.*why"):
        provider.end(pod)
    api.fail["DELETE"] = [http_error(500, BrokenBody()), TimeoutError()]
    provider.end(pod)
    assert not api.pods


def test_a_pod_that_may_still_run_is_named_when_its_creation_failed(
    api: MadeUpApi, capsys: pytest.CaptureFixture
) -> None:
    api.lose_the_answer = TimeoutError("timed out")
    api.fail["GET"] = [OSError("no network") for _ in range(5)]
    with pytest.raises(RemoteFailed, match="did not answer POST"):
        RunPod(_KEY).create(_CARD)
    (pod,) = api.pods.values()
    assert f"{pod['name']} may still run" in capsys.readouterr().err


def test_the_first_error_is_raised_when_nothing_can_be_printed_any_more(
    api: MadeUpApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ClosedTerminal:
        def write(self, text: str) -> None:
            raise BrokenPipeError

    def lose_the_terminal(_: float) -> None:
        monkeypatch.setattr(sys, "stderr", ClosedTerminal())
        raise RemoteFailed("the wait stopped")

    api.fail["DELETE"] = [OSError("no network") for _ in range(5)]
    monkeypatch.setattr(time, "sleep", lose_the_terminal)
    with pytest.raises(RemoteFailed, match="the wait stopped"):
        RunPod(_KEY).create(_CARD)
