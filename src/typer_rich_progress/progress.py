"""The renderer: an overall bar plus an optional per-worker status table."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from types import TracebackType
from typing import TYPE_CHECKING, TypeAlias, TypeVar

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.progress import BarColumn, Progress, TaskID, TextColumn
from rich.table import Table

from .environment import resolve_animation
from .eta import EtaEstimator
from .reporter import EventQueue, WorkerReporter, drain_queue

if TYPE_CHECKING:  # pragma: no cover
    from multiprocessing.managers import SyncManager

__all__ = ["BatchProgress", "TimeSource", "format_duration"]

T = TypeVar("T")

TimeSource: TypeAlias = Callable[[], float]
"""A monotonic clock returning seconds. Injected so tests can drive time exactly."""


def format_duration(seconds: float | None) -> str:
    """Render a duration compactly (``--`` when unknown, then ``12.3s`` / ``4m12s``)."""
    if seconds is None:
        return "--"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


class BatchProgress:
    """A progress display for a batch job, usable as a context manager.

    It renders one overall bar with the completed count, percentage, elapsed time, a
    smoothed ETA and throughput, and optionally a table showing what each worker is
    currently on. When the output is not an interactive terminal it degrades to periodic
    plain-text lines containing the same numbers, with no escape sequences at all.

    Example:
        >>> from io import StringIO
        >>> from rich.console import Console
        >>> console = Console(file=StringIO())
        >>> with BatchProgress(total=3, description="Warping", console=console) as p:
        ...     for _ in p.track(range(3)):
        ...         pass
        >>> p.completed
        3

    Args:
        total: Number of items the job will process. May be ``None`` for an unbounded
            job, in which case no percentage or ETA is shown.
        description: Label for the overall bar.
        workers: Number of workers, used to decide whether the per-worker table is worth
            showing and to size it.
        console: Console to render to. Defaults to a fresh :class:`rich.console.Console`.
        enabled: ``False`` forces plain-text mode, ``True`` forces animation, ``None``
            detects from the environment.
        env: Environment mapping used for that detection. Pass ``{}`` in tests so the
            surrounding CI environment cannot change the outcome.
        time_source: Monotonic clock. Injectable so ETA and throughput can be tested
            exactly, with no sleeps.
        alpha: EWMA smoothing factor for the ETA. See
            :class:`~typer_rich_progress.eta.EtaEstimator`.
        plain_interval: Minimum seconds between plain-text progress lines.
        show_workers: Force the per-worker table on or off. Defaults to showing it when
            ``workers`` is greater than one.
    """

    def __init__(
        self,
        total: int | None = None,
        description: str = "Processing",
        *,
        workers: int | None = None,
        console: Console | None = None,
        enabled: bool | None = None,
        env: Mapping[str, str] | None = None,
        time_source: TimeSource = time.monotonic,
        alpha: float = 0.15,
        plain_interval: float = 5.0,
        show_workers: bool | None = None,
    ) -> None:
        if total is not None and total < 0:
            raise ValueError(f"total must be >= 0, got {total}")
        if workers is not None and workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")

        self.total = total
        self.description = description
        self.workers = workers
        self.console = console if console is not None else Console()
        self.time_source = time_source
        self.plain_interval = plain_interval

        decision = resolve_animation(self.console, enabled=enabled, env=env)
        self.animate = decision.animate
        self.fallback_reason = "" if decision.animate else decision.reason
        self.show_workers = (workers or 0) > 1 if show_workers is None else show_workers

        self.completed = 0
        self.eta = EtaEstimator(alpha=alpha, start=time_source())
        self._start = self.eta.start
        self._stages: dict[str, str] = {}
        self._worker_counts: dict[str, int] = {}
        self._last_plain = self.eta.start
        self._queue: EventQueue | None = None
        self._manager: SyncManager | None = None
        self._live: Live | None = None
        self._task: TaskID | None = None
        self._progress: Progress | None = None
        self._finished = False

    # -- lifecycle ---------------------------------------------------------------

    def __enter__(self) -> BatchProgress:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop(failed=exc_type is not None)

    def start(self) -> None:
        """Begin rendering and reset the clock. Idempotent."""
        if self._live is not None or self._finished:
            return
        now = self.time_source()
        self._start = now
        self._last_plain = now
        self.eta.reset(now)
        if self.animate:
            self._progress = Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(bar_width=24),
                TextColumn("{task.completed}/{task.total}"),
                TextColumn("{task.percentage:>5.1f}%"),
                TextColumn("{task.fields[stats]}"),
                console=self.console,
                get_time=self.time_source,
                auto_refresh=False,
            )
            self._task = self._progress.add_task(
                self.description, total=self.total, stats=self._stats_text()
            )
            self._live = Live(
                self._renderable(),
                console=self.console,
                auto_refresh=False,
                transient=False,
            )
            self._live.start()
            self._live.refresh()
        else:
            self._write_plain(self._plain_line("start"))

    def stop(self, *, failed: bool = False) -> None:
        """Finish rendering, flush a final summary line and release resources."""
        if self._finished:
            return
        self._finished = True
        self.drain()
        if self._live is not None:
            self._live.refresh()
            self._live.stop()
            self._live = None
        if not self.animate:
            self._write_plain(self._plain_line("failed" if failed else "done"))
        if self._manager is not None:
            self._manager.shutdown()
            self._manager = None
            self._queue = None

    # -- progress reporting ------------------------------------------------------

    def advance(self, n: int = 1, *, worker: str | None = None, stage: str | None = None) -> None:
        """Record ``n`` completed items, optionally attributing them to a worker.

        Raises:
            ValueError: If ``n`` is not positive.
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        now = self.time_source()
        self.completed += n
        self.eta.record(now, n)
        if worker is not None:
            self._worker_counts[worker] = self._worker_counts.get(worker, 0) + n
            if stage is not None:
                self._stages[worker] = stage
        self._refresh(now)

    def set_stage(self, worker: str, stage: str) -> None:
        """Set the stage label shown for ``worker`` without changing any counter."""
        self._stages[worker] = stage
        self._refresh(self.time_source())

    def track(self, iterable: Iterable[T]) -> Iterator[T]:
        """Yield from ``iterable``, advancing the display after each item.

        A drop-in replacement for :func:`rich.progress.track` that also feeds the ETA
        model. Items are counted *after* the consumer has processed them, so the measured
        interval includes the caller's work rather than just the time to produce a value.
        """
        started = self._live is not None or not self.animate
        if not started:
            self.start()
        for item in iterable:
            yield item
            self.advance()

    def reporter(self, worker: str = "main") -> WorkerReporter:
        """Create a :class:`WorkerReporter` bound to this display's event queue."""
        return WorkerReporter(self.event_queue(), worker)

    def event_queue(self) -> EventQueue:
        """Return the queue workers publish events onto, creating it on first use.

        A :class:`multiprocessing.managers.SyncManager` queue is used because it is the
        only queue flavour that survives being pickled as an argument to a
        :class:`~concurrent.futures.ProcessPoolExecutor` task. The manager process is
        started lazily — jobs that never report worker stages never pay for it — and is
        shut down by :meth:`stop`.
        """
        if self._queue is None:
            import multiprocessing

            self._manager = multiprocessing.Manager()
            self._queue = self._manager.Queue()
        if self._queue is None:  # pragma: no cover - defensive
            raise RuntimeError("failed to create a worker event queue")
        return self._queue

    @property
    def queue(self) -> EventQueue | None:
        """The worker event queue, or ``None`` if none has been created or adopted."""
        return self._queue

    def use_queue(self, queue: EventQueue) -> None:
        """Adopt an externally created queue instead of starting a manager.

        Useful for asyncio jobs, where a plain :class:`queue.Queue` is enough, and in
        tests.
        """
        if self._manager is not None:
            raise RuntimeError("a manager queue is already in use for this progress display")
        self._queue = queue

    def drain(self) -> int:
        """Apply every pending worker event and return how many were consumed."""
        if self._queue is None:
            return 0
        count = 0
        advanced = 0
        for event in drain_queue(self._queue):
            count += 1
            if event.kind == "stage":
                self._stages[event.worker] = event.stage
            else:
                advanced += event.advance
                self._worker_counts[event.worker] = (
                    self._worker_counts.get(event.worker, 0) + event.advance
                )
        if advanced:
            self.advance(advanced)
        elif count:
            self._refresh(self.time_source())
        return count

    # -- rendering ---------------------------------------------------------------

    @property
    def elapsed(self) -> float:
        """Seconds since :meth:`start`."""
        return max(self.time_source() - self._start, 0.0)

    @property
    def remaining(self) -> int | None:
        """Items left to process, or ``None`` when ``total`` is unknown."""
        return None if self.total is None else max(self.total - self.completed, 0)

    def summary(self) -> str:
        """One-line plain-text summary of the current state, free of any escape codes."""
        parts = [f"{self.description}:", f"{self.completed}/{self.total or '?'}"]
        if self.total:
            parts.append(f"({100.0 * self.completed / self.total:.1f}%)")
        parts.append(f"elapsed {format_duration(self.elapsed)}")
        remaining = self.remaining
        if remaining is not None:
            parts.append(f"eta {format_duration(self.eta.eta_seconds(remaining))}")
        rate = self.eta.items_per_second
        parts.append(f"{rate:.2f} items/s" if rate is not None else "-- items/s")
        return " ".join(parts)

    def _stats_text(self) -> str:
        remaining = self.remaining
        eta = "--" if remaining is None else format_duration(self.eta.eta_seconds(remaining))
        rate = self.eta.items_per_second
        rate_text = f"{rate:.2f}/s" if rate is not None else "--/s"
        return f"{format_duration(self.elapsed)} elapsed | ETA {eta} | {rate_text}"

    def _worker_table(self) -> Table:
        table = Table(box=None, pad_edge=False, expand=False)
        table.add_column("Worker", style="cyan", no_wrap=True)
        table.add_column("Stage", overflow="ellipsis")
        table.add_column("Done", justify="right")
        for worker in sorted(self._stages | dict.fromkeys(self._worker_counts, "")):
            table.add_row(
                worker,
                self._stages.get(worker, "idle"),
                str(self._worker_counts.get(worker, 0)),
            )
        return table

    def _renderable(self) -> RenderableType:
        assert self._progress is not None
        if not self.show_workers:
            return self._progress
        return Group(self._progress, self._worker_table())

    def _refresh(self, now: float) -> None:
        if self.animate:
            if self._progress is not None and self._task is not None:
                self._progress.update(
                    self._task, completed=self.completed, stats=self._stats_text()
                )
            if self._live is not None:
                self._live.update(self._renderable(), refresh=True)
            return
        if now - self._last_plain >= self.plain_interval:
            self._last_plain = now
            self._write_plain(self.summary())

    def _plain_line(self, phase: str) -> str:
        if phase == "start":
            total = "?" if self.total is None else str(self.total)
            note = f" ({self.fallback_reason})" if self.fallback_reason else ""
            return f"{self.description}: starting, {total} items{note}"
        return f"{self.summary()} [{phase}]"

    def _write_plain(self, line: str) -> None:
        """Write a line straight to the console's file.

        Deliberately bypasses :meth:`rich.console.Console.print`: in fallback mode the
        output is going to a log, and it must be byte-for-byte plain even if the caller
        handed us a console configured with ``force_terminal=True``.
        """
        self.console.file.write(line + "\n")
        self.console.file.flush()
