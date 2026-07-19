from __future__ import annotations

import multiprocessing
import queue

import pytest

from typer_rich_progress import ProgressEvent, WorkerReporter, drain_queue


def emit(queue_proxy, label: str) -> str:
    """Runs in a child process: publish a stage and an advance, then return."""
    reporter = WorkerReporter(queue_proxy, multiprocessing.current_process().name)
    reporter.stage(f"warping {label}")
    reporter.advance(2)
    return reporter.worker


def test_reporter_puts_well_formed_events():
    q: queue.Queue[ProgressEvent] = queue.Queue()
    reporter = WorkerReporter(q, "w1")
    reporter.stage("reading")
    reporter.advance(3)

    events = list(drain_queue(q))
    assert events == [
        ProgressEvent(worker="w1", kind="stage", stage="reading"),
        ProgressEvent(worker="w1", kind="advance", advance=3),
    ]


def test_advance_rejects_non_positive():
    reporter = WorkerReporter(queue.Queue(), "w1")
    with pytest.raises(ValueError, match="n must be >= 1"):
        reporter.advance(0)


def test_drain_stops_at_the_limit_and_leaves_the_rest():
    q: queue.Queue[ProgressEvent] = queue.Queue()
    reporter = WorkerReporter(q, "w1")
    for _ in range(5):
        reporter.advance()

    assert len(list(drain_queue(q, limit=2))) == 2
    assert len(list(drain_queue(q))) == 3
    assert list(drain_queue(q)) == []


def test_progress_events_pickle_cleanly():
    import pickle

    event = ProgressEvent(worker="w1", kind="stage", stage="warping")
    assert pickle.loads(pickle.dumps(event)) == event


def test_events_survive_a_manager_queue_round_trip():
    """The real constraint: a manager proxy queue can be pickled into a child process."""
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        q = manager.Queue()
        process = ctx.Process(target=emit, args=(q, "tile-a"))
        process.start()
        process.join(timeout=60)
        assert process.exitcode == 0

        events = []
        while not q.empty():
            events.append(q.get_nowait())

    kinds = [(e.kind, e.stage, e.advance) for e in events]
    assert ("stage", "warping tile-a", 0) in kinds
    assert ("advance", "", 2) in kinds
    assert all(e.worker for e in events)
