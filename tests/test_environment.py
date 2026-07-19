from __future__ import annotations

import io

import pytest
from rich.console import Console

from typer_rich_progress import resolve_animation


@pytest.fixture
def tty_console() -> Console:
    return Console(file=io.StringIO(), force_terminal=True, width=100)


def test_animates_in_an_interactive_terminal(tty_console):
    decision = resolve_animation(tty_console, env={"TERM": "xterm-256color"})
    assert decision.animate is True
    assert bool(decision) is True
    assert decision.reason == "interactive terminal"


@pytest.mark.parametrize(
    ("env", "reason"),
    [
        ({"NO_COLOR": "1"}, "NO_COLOR is set"),
        ({"CI": "true"}, "CI is set"),
        ({"TERM": "dumb"}, "TERM is dumb"),
        ({"TERM": "DUMB"}, "TERM is dumb"),
        ({"TERM": "unknown"}, "TERM is dumb"),
    ],
)
def test_environment_disables_animation(tty_console, env, reason):
    decision = resolve_animation(tty_console, env=env)
    assert decision.animate is False
    assert decision.reason == reason


def test_non_terminal_disables_animation():
    console = Console(file=io.StringIO(), width=100)
    decision = resolve_animation(console, env={})
    assert decision.animate is False
    assert decision.reason == "output is not a terminal"


def test_explicit_override_beats_everything(tty_console):
    assert resolve_animation(tty_console, enabled=False, env={}).animate is False
    off = Console(file=io.StringIO(), width=100)
    assert resolve_animation(off, enabled=True, env={"CI": "1"}).animate is True


def test_defaults_to_os_environ(monkeypatch, tty_console):
    monkeypatch.setenv("NO_COLOR", "1")
    assert resolve_animation(tty_console).animate is False
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    assert resolve_animation(tty_console).animate is True
