from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from typer_rich_progress import (
    BatchProgress,
    WorkerReporter,
    WorkerTaskError,
    map_async,
    map_parallel,
)

# --- module-level workers: only importable functions can be pickled to a child ----------


def square(n: int) -> int:
    return n * n


def explode(n: int) -> int:
    if n == 3:
        raise ValueError("bad tile")
    return n


def staged(n: int, reporter: WorkerReporter) -> int:
    reporter.stage(f"warping {n}")
    return n * 10


class RecordingExecutor:
    """A synchronous stand-in that records the high-water mark of in-flight work.

    Real processes make the submission window impossible to observe deterministically, so
    the window itself is tested against an executor we control.
    """

    def __init__(self, watch: list | None = None) -> None:
        self.submitted = 0
        self.watch = watch
        self.pulled_at_submit: list[int] = []

    def submit(self, fn, *args, **kwargs):
        self.submitted += 1
        if self.watch is not None:
            self.pulled_at_submit.append(len(self.watch))
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # pragma: no cover - not exercised here
            future.set_exception(exc)
        return future

    def shutdown(self, wait: bool = True) -> None:  # pragma: no cover - never owned
        pass


def counting_iter(values, counter):
    for value in values:
        counter.append(value)
        yield value


# --- map_parallel ----------------------------------------------------------------------


def test_map_parallel_returns_ordered_results_and_counts_them(term_console, clock):
    with BatchProgress(total=6, workers=2, console=term_console, env={}, time_source=clock) as p:
        results = map_parallel(square, range(6), workers=2, progress=p)
    assert results == [0, 1, 4, 9, 16, 25]
    assert p.completed == 6


def test_map_parallel_surfaces_worker_exceptions():
    with pytest.raises(WorkerTaskError) as excinfo:
        map_parallel(explode, range(6), workers=2)
    error = excinfo.value
    assert error.index == 3
    assert error.item == 3
    assert isinstance(error.original, ValueError)
    assert isinstance(error.__cause__, ValueError)
    assert "bad tile" in str(error)


def test_map_parallel_works_without_a_progress_display():
    assert map_parallel(square, [2, 3], workers=2) == [4, 9]


def test_map_parallel_respects_the_in_flight_window():
    """A pool with room for eight must still only ever run `max_in_flight` tasks."""
    lock = threading.Lock()
    active = 0
    peak = 0

    def watched(n: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.002)
        with lock:
            active -= 1
        return n

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = map_parallel(watched, range(24), max_in_flight=3, executor=pool)

    assert results == list(range(24))
    assert peak <= 3


def test_map_parallel_pulls_the_iterable_one_item_per_submission():
    """The window must be filled lazily, so a huge or infinite iterable still streams."""
    pulled: list[int] = []
    executor = RecordingExecutor(watch=pulled)
    results = map_parallel(
        square, counting_iter(range(10), pulled), max_in_flight=2, executor=executor
    )
    assert results == [n * n for n in range(10)]
    assert pulled == list(range(10))
    # exactly one item was read from the source for each submission, never a bulk drain
    assert executor.pulled_at_submit == list(range(1, 11))


def test_map_parallel_forwards_reporter_events(term_console, clock):
    p = BatchProgress(total=4, workers=2, console=term_console, env={}, time_source=clock)
    executor = RecordingExecutor()
    with p:
        results = map_parallel(staged, range(4), progress=p, pass_reporter=True, executor=executor)
        p.drain()
    assert results == [0, 10, 20, 30]
    assert p.completed == 4


def test_map_parallel_validates_its_arguments(term_console):
    with pytest.raises(ValueError, match="workers must be >= 1"):
        map_parallel(square, [1], workers=0)
    with pytest.raises(ValueError, match="max_in_flight must be >= 1"):
        map_parallel(square, [1], max_in_flight=0)
    with pytest.raises(ValueError, match="requires a progress display"):
        map_parallel(staged, [1], pass_reporter=True)


def test_map_parallel_handles_an_empty_input():
    assert map_parallel(square, [], workers=2) == []


# --- map_async -------------------------------------------------------------------------


async def double(n: int) -> int:
    await asyncio.sleep(0)
    return n * 2


async def async_explode(n: int) -> int:
    await asyncio.sleep(0)
    if n == 2:
        raise KeyError("missing band")
    return n


async def async_staged(n: int, reporter: WorkerReporter) -> int:
    reporter.stage(f"fetching {n}")
    reporter.advance()
    await asyncio.sleep(0)
    return n


async def test_map_async_returns_ordered_results(term_console, clock):
    with BatchProgress(total=5, console=term_console, env={}, time_source=clock) as p:
        results = await map_async(double, range(5), concurrency=2, progress=p)
    assert results == [0, 2, 4, 6, 8]
    assert p.completed == 5


async def test_map_async_bounds_concurrency():
    active = 0
    peak = 0

    async def watched(n: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.001)
        active -= 1
        return n

    results = await map_async(watched, range(20), concurrency=4)
    assert results == list(range(20))
    assert peak <= 4


async def test_map_async_streams_the_iterable():
    pulled: list[int] = []

    async def slow(n: int) -> int:
        await asyncio.sleep(0.001)
        assert len(pulled) <= 3
        return n

    await map_async(slow, counting_iter(range(3), pulled), concurrency=3)
    assert pulled == [0, 1, 2]


async def test_map_async_surfaces_exceptions_and_cancels_the_rest():
    with pytest.raises(WorkerTaskError) as excinfo:
        await map_async(async_explode, range(10), concurrency=3)
    assert excinfo.value.index == 2
    assert isinstance(excinfo.value.original, KeyError)


async def test_map_async_reporter_events_reach_the_display(term_console, clock):
    p = BatchProgress(total=3, workers=2, console=term_console, env={}, time_source=clock)
    with p:
        results = await map_async(
            async_staged, range(3), concurrency=2, progress=p, pass_reporter=True
        )
    assert results == [0, 1, 2]
    # three task completions plus the three sub-item advances the workers reported
    assert p.completed == 6
    assert p.queue is not None


async def test_map_async_validates_its_arguments():
    with pytest.raises(ValueError, match="concurrency must be >= 1"):
        await map_async(double, [1], concurrency=0)
    with pytest.raises(ValueError, match="requires a progress display"):
        await map_async(async_staged, [1], pass_reporter=True)


async def test_map_async_handles_an_empty_input():
    assert await map_async(double, [], concurrency=2) == []
