"""Consistent Rich progress for multiprocessing and asyncio batch jobs.

The core package imports only :mod:`rich`. The Typer helpers live in
:mod:`typer_rich_progress.typer_support` and are re-exported lazily, so importing this
package never requires the optional ``typer`` extra to be installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .environment import AnimationDecision, resolve_animation
from .eta import EtaEstimator
from .parallel import WorkerTaskError, map_async, map_parallel, run_with_reporter
from .progress import BatchProgress, TimeSource, format_duration
from .reporter import EventQueue, ProgressEvent, WorkerReporter, drain_queue

if TYPE_CHECKING:  # pragma: no cover
    from .typer_support import ProgressOptions, typer_progress_options

__version__ = "0.1.0"

__all__ = [
    "AnimationDecision",
    "BatchProgress",
    "EtaEstimator",
    "EventQueue",
    "ProgressEvent",
    "ProgressOptions",
    "TimeSource",
    "WorkerReporter",
    "WorkerTaskError",
    "__version__",
    "drain_queue",
    "format_duration",
    "map_async",
    "map_parallel",
    "resolve_animation",
    "run_with_reporter",
    "typer_progress_options",
]

_LAZY = {"ProgressOptions", "typer_progress_options"}


def __getattr__(name: str) -> Any:
    """Import the Typer helpers on first access, not at package import time."""
    if name in _LAZY:
        from . import typer_support

        return getattr(typer_support, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
