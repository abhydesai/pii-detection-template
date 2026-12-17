"""The tests run with the network blocked, so none of them can depend on a server."""

import socket

import pytest
from pytest_socket import SocketBlockedError


def test_a_test_cannot_open_a_network_connection() -> None:
    with pytest.raises(SocketBlockedError):
        socket.create_connection(("127.0.0.1", 9))
