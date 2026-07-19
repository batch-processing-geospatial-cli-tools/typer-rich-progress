from __future__ import annotations

import io
import re

import pytest
from rich.console import Console

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class FakeClock:
    """A manually advanced monotonic clock, so timing assertions are exact."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def buffer() -> io.StringIO:
    return io.StringIO()


@pytest.fixture
def term_console(buffer: io.StringIO) -> Console:
    """A console that pretends to be a terminal, rendering into a string buffer."""
    return Console(file=buffer, force_terminal=True, width=100, legacy_windows=False)


@pytest.fixture
def plain_console(buffer: io.StringIO) -> Console:
    return Console(file=buffer, width=100)
