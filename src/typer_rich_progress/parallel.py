"""Bounded parallel and async maps that drive a :class:`BatchProgress` from the parent.

Both helpers submit work in a *bounded in-flight window* rather than materialising the
whole input. A batch job over a few hundred thousand files should not need a few hundred
thousand futures resident in memory, and an unbounded submit loop also destroys the ETA
signal because every item is "started" at once. The trade-offs between the process pool
and the asyncio version are covered in "Multiprocessing vs Asyncio for Raster Batch Jobs"
on batch-processing.com.
"""

from __future__ import annotations

import asyncio
import multiprocessing
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ProcessPoolExecutor
from concurrent.futures import wait as futures_wait
from typing import TypeVar

from .progress import BatchProgress
from .reporter import EventQueue, WorkerReporter

__all__ = ["WorkerTaskError", "map_async", "map_parallel", "run_with_reporter"]

T = TypeVar("T")
R = TypeVar("R")


class WorkerTaskError(RuntimeError):
    """Raised when a worker task fails, naming the item that caused it.

    The original exception is kept as ``__cause__`` and as :attr:`original`, so callers
    can still branch on the real error type. Failures are never swallowed: the first one
    cancels the remaining window and propagates.
    """

    def __init__(self, index: int, item: object, original: BaseException) -> None:
        self.index = index
        self.item = item
        self.original = original
        super().__init__(f"item {index} ({item!r}) failed: {type(original).__name__}: {original}")


def run_with_reporter(
    fn: Callable[[T, WorkerReporter], R],
    item: T,
    queue: EventQueue,
) -> R:
    """Call ``fn(item, reporter)`` in the worker, building the reporter locally.

    Defined at module level on purpose: it is what actually gets pickled and sent to the
    child, and only module-level functions are picklable. The worker identity is resolved
    inside the child, because the parent has no way to know which process will pick the
    task up.
    """
    reporter = WorkerReporter(queue, multiprocessing.current_process().name)
    return fn(item, reporter)


def map_parallel(
    fn: Callable[..., R],
    items: Iterable[T],
    *,
    workers: int = 4,
    progress: BatchProgress | None = None,
    max_in_flight: int | None = None,
    pass_reporter: bool = False,
    executor: Executor | None = None,
) -> list[R]:
    """Run ``fn`` over ``items`` in a process pool, updating ``progress`` as futures land.

    Args:
        fn: A module-level (picklable) function taking one item, or — when
            ``pass_reporter`` is true — ``(item, reporter)``.
        items: Any iterable. It is consumed lazily, so generators over huge directory
            listings are fine.
        workers: Pool size. Ignored when ``executor`` is supplied.
        progress: Display to advance. Its worker event queue is used when
            ``pass_reporter`` is set.
        max_in_flight: Size of the submission window; defaults to ``2 * workers`` so
            there is always a queued task ready when one finishes.
        pass_reporter: Give each call a :class:`WorkerReporter` for stage updates.
        executor: An existing executor to use instead of creating a
            :class:`~concurrent.futures.ProcessPoolExecutor`. It is not shut down here.

    Returns:
        The results, in the order of ``items``.

    Raises:
        ValueError: If ``workers`` or ``max_in_flight`` is not positive.
        WorkerTaskError: If any task raises. Outstanding futures are cancelled first.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    window = max_in_flight if max_in_flight is not None else workers * 2
    if window < 1:
        raise ValueError(f"max_in_flight must be >= 1, got {window}")

    queue = progress.event_queue() if (pass_reporter and progress is not None) else None
    if pass_reporter and queue is None:
        raise ValueError("pass_reporter=True requires a progress display to carry the queue")

    owned = executor is None
    pool = executor if executor is not None else ProcessPoolExecutor(max_workers=workers)
    try:
        return _drive(pool, fn, items, window, progress, queue)
    finally:
        if owned:
            pool.shutdown(wait=True)


def _drive(
    pool: Executor,
    fn: Callable[..., R],
    items: Iterable[T],
    window: int,
    progress: BatchProgress | None,
    queue: EventQueue | None,
) -> list[R]:
    """Submit/collect loop shared by every :func:`map_parallel` configuration."""
    source = enumerate(items)
    pending: dict[Future[R], tuple[int, T]] = {}
    results: dict[int, R] = {}
    exhausted = False

    def submit_more() -> None:
        nonlocal exhausted
        while not exhausted and len(pending) < window:
            try:
                index, item = next(source)
            except StopIteration:
                exhausted = True
                return
            if queue is not None:
                future = pool.submit(run_with_reporter, fn, item, queue)
            else:
                future = pool.submit(fn, item)
            pending[future] = (index, item)

    try:
        submit_more()
        while pending:
            done, _ = futures_wait(list(pending), return_when=FIRST_COMPLETED)
            for future in done:
                index, item = pending.pop(future)
                try:
                    results[index] = future.result()
                except Exception as exc:
                    raise WorkerTaskError(index, item, exc) from exc
                if progress is not None:
                    progress.advance()
            if progress is not None:
                progress.drain()
            submit_more()
    except BaseException:
        for future in pending:
            future.cancel()
        raise

    return [results[i] for i in sorted(results)]


async def map_async(
    coro_fn: Callable[..., Awaitable[R]],
    items: Iterable[T],
    *,
    concurrency: int = 8,
    progress: BatchProgress | None = None,
    pass_reporter: bool = False,
) -> list[R]:
    """Run ``coro_fn`` over ``items`` with bounded concurrency, updating ``progress``.

    The bound is enforced by only ever holding ``concurrency`` tasks in flight — the
    asyncio equivalent of a semaphore, with the added benefit that the input iterable is
    pulled from lazily instead of being turned into a task list up front.

    Args:
        coro_fn: Coroutine function taking one item, or ``(item, reporter)`` when
            ``pass_reporter`` is set.
        items: Any iterable, consumed lazily.
        concurrency: Maximum number of simultaneously running tasks.
        progress: Display to advance as tasks resolve.
        pass_reporter: Give each call a :class:`WorkerReporter`. For asyncio the queue is
            a plain in-process queue, since there is no process boundary to cross.

    Returns:
        The results, in the order of ``items``.

    Raises:
        ValueError: If ``concurrency`` is not positive.
        WorkerTaskError: If any task raises. Remaining tasks are cancelled and awaited.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    queue: EventQueue | None = None
    if pass_reporter:
        if progress is None:
            raise ValueError("pass_reporter=True requires a progress display to carry the queue")
        queue = _ensure_async_queue(progress)

    source = enumerate(items)
    pending: set[asyncio.Task[tuple[int, R]]] = set()
    owners: dict[asyncio.Task[tuple[int, R]], tuple[int, T]] = {}
    results: dict[int, R] = {}
    exhausted = False

    async def run(index: int, item: T) -> tuple[int, R]:
        if queue is not None:
            reporter = WorkerReporter(queue, f"task-{index % concurrency}")
            return index, await coro_fn(item, reporter)
        return index, await coro_fn(item)

    try:
        while True:
            while not exhausted and len(pending) < concurrency:
                try:
                    index, item = next(source)
                except StopIteration:
                    exhausted = True
                    break
                task = asyncio.create_task(run(index, item))
                pending.add(task)
                owners[task] = (index, item)
            if not pending:
                break
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                index, item = owners.pop(task)
                try:
                    _, value = task.result()
                except Exception as exc:
                    raise WorkerTaskError(index, item, exc) from exc
                results[index] = value
                if progress is not None:
                    progress.advance()
            if progress is not None:
                progress.drain()
    except BaseException:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        raise

    return [results[i] for i in sorted(results)]


def _ensure_async_queue(progress: BatchProgress) -> EventQueue:
    """Attach a cheap in-process queue to ``progress`` if it has none yet."""
    existing = progress.queue
    if existing is not None:
        return existing
    import queue as _queue

    plain: EventQueue = _queue.Queue()
    progress.use_queue(plain)
    return plain
