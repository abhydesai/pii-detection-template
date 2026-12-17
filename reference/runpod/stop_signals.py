"""What the signals that stop a program do while a pod may be running."""

import signal
import sys
from collections.abc import Generator
from contextlib import contextmanager


def exit_on_stop_signals() -> None:
    """Exit in the normal way when told to stop or when the terminal closes.

    The code that ends a pod then runs. Ctrl-C does that by itself, and a signal that is
    ignored, as under `nohup`, stays so.
    """
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, lambda number, _: sys.exit(128 + number))


@contextmanager
def stop_signals_ignored() -> Generator[None]:
    """Let no signal, such as a second Ctrl-C, cut short what ends a pod."""
    numbers = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    before = {number: signal.signal(number, signal.SIG_IGN) for number in numbers}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
