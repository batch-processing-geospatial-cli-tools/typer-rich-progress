"""Deciding whether an animated progress display is appropriate.

A progress bar that redraws itself is a good experience in a terminal and a disaster in
a log file: cursor-movement escapes turn a CI job's output into an unreadable smear, and
`NO_COLOR` exists precisely so users can ask tools to stop. The rules here are the ones
described in "Detecting Non-TTY Output and Disabling Rich Color" on batch-processing.com.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from rich.console import Console

__all__ = ["AnimationDecision", "resolve_animation"]


@dataclass(frozen=True)
class AnimationDecision:
    """Whether to animate, and the human-readable reason why not."""

    animate: bool
    reason: str

    def __bool__(self) -> bool:
        return self.animate


def resolve_animation(
    console: Console,
    *,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> AnimationDecision:
    """Decide whether ``console`` should get a live, redrawing progress display.

    Args:
        console: The console the display would be written to.
        enabled: Explicit override. ``False`` always wins and disables animation;
            ``True`` skips the environment sniffing and forces it on (useful for demos
            and for recording terminal casts). ``None`` means "detect".
        env: Environment mapping to inspect, defaulting to :data:`os.environ`. Injecting
            it keeps the decision testable without mutating process state.

    Returns:
        An :class:`AnimationDecision` whose ``reason`` explains the outcome, so a CLI can
        say *why* it fell back instead of leaving the user guessing.
    """
    if enabled is False:
        return AnimationDecision(False, "explicitly disabled")
    if enabled is True:
        return AnimationDecision(True, "explicitly enabled")

    environ = os.environ if env is None else env

    if environ.get("NO_COLOR"):
        return AnimationDecision(False, "NO_COLOR is set")
    if environ.get("CI"):
        return AnimationDecision(False, "CI is set")
    if environ.get("TERM", "").lower() in {"dumb", "unknown"}:
        return AnimationDecision(False, "TERM is dumb")
    if not console.is_terminal:
        return AnimationDecision(False, "output is not a terminal")
    return AnimationDecision(True, "interactive terminal")
