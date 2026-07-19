"""Worker-side progress reporting.

Only the parent process owns the terminal. A child process that tries to draw to it will
interleave escape sequences with its siblings and corrupt the display, so children never
render — they publish small immutable events onto a queue and the parent's renderer
drains them.

Pickling constraints, because they bite everyone once:

* A :class:`WorkerReporter` holds a queue. For :mod:`multiprocessing` that queue must be
  a proxy from a :class:`multiprocessing.managers.SyncManager` (``Manager().Queue()``);
  a plain :class:`multiprocessing.Queue` cannot be pickled into an argument of a
  :class:`~concurrent.futures.ProcessPoolExecutor` task. Manager proxies can.
* The event objects themselves are plain frozen dataclasses of ``str``/``int``, so they
  pickle cheaply and never drag user objects across the process boundary.
* The function you hand to :func:`~typer_rich_progress.parallel.map_parallel` must be
  importable at module level in the child. Lambdas, closures and locally-defined
  functions are not picklable and will fail before any work happens.
"""

from __future__ import annotations

import queue as _queue
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, Protocol

__all__ = ["EventQueue", "ProgressEvent", "WorkerReporter", "drain_queue"]

EventKind = Literal["stage", "advance"]


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """A single message from a worker to the renderer.

    Attributes:
        worker: Identifier of the worker that produced the event, used as the row key in
            the per-worker status table.
        kind: ``"stage"`` to change what the worker is shown as doing, ``"advance"`` to
            add to the overall completed count.
        stage: The new stage label, for ``kind="stage"``.
        advance: How many items completed, for ``kind="advance"``.
    """

    worker: str
    kind: EventKind
    stage: str = ""
    advance: int = 0


class EventQueue(Protocol):
    """The subset of the queue interface that reporters and renderers rely on.

    Both :class:`queue.Queue` and a manager's queue proxy satisfy this, which is what
    lets the same reporter serve threads, processes and asyncio tasks.
    """

    def put(self, item: ProgressEvent) -> None: ...  # pragma: no cover - protocol

    def get_nowait(self) -> ProgressEvent: ...  # pragma: no cover - protocol


class WorkerReporter:
    """Handle a worker uses to publish what it is currently doing.

    Example:
        >>> def warp(path, reporter):
        ...     reporter.stage(f"warping {path.name}")
        ...     ...
        ...     reporter.advance()

    Args:
        queue: Queue the events are published on. See the module docstring for the
            pickling rules that apply to it.
        worker: Identifier for this worker. :func:`map_parallel` fills this in with the
            child process name.
    """

    __slots__ = ("_queue", "_worker")

    def __init__(self, queue: EventQueue, worker: str) -> None:
        self._queue = queue
        self._worker = worker

    @property
    def worker(self) -> str:
        """The identifier this reporter publishes under."""
        return self._worker

    def stage(self, name: str) -> None:
        """Announce that this worker has moved on to stage ``name``.

        Stage updates are advisory: they change a label, never the counters, so it is
        safe to call this as often as is useful.
        """
        self._queue.put(ProgressEvent(worker=self._worker, kind="stage", stage=name))

    def advance(self, n: int = 1) -> None:
        """Report ``n`` completed items.

        Use this only for sub-items *inside* one task. :func:`map_parallel` and
        :func:`map_async` already count the task itself when its future resolves, so
        calling ``advance()`` for the task as a whole would double-count it.

        Raises:
            ValueError: If ``n`` is not positive.
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self._queue.put(ProgressEvent(worker=self._worker, kind="advance", advance=n))


def drain_queue(queue: EventQueue, *, limit: int = 1024) -> Iterator[ProgressEvent]:
    """Yield every event currently waiting on ``queue`` without blocking.

    ``limit`` caps how many events a single drain will consume. A worker in a tight loop
    can produce events faster than the renderer refreshes, and an unbounded drain would
    let the renderer starve; stopping early simply defers the rest to the next refresh.
    """
    for _ in range(limit):
        try:
            yield queue.get_nowait()
        except _queue.Empty:
            return
