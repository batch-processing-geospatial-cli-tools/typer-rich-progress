from __future__ import annotations

import queue

import pytest
from rich.console import Console

from typer_rich_progress import BatchProgress, ProgressEvent, format_duration

from .conftest import ANSI


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (None, "--"),
        (0.0, "0.0s"),
        (12.34, "12.3s"),
        (59.9, "59.9s"),
        (60.0, "1m00s"),
        (612.0, "10m12s"),
        (3600.0, "1h00m"),
        (7830.0, "2h10m"),
    ],
)
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected


def test_rejects_invalid_construction():
    with pytest.raises(ValueError, match="total must be >= 0"):
        BatchProgress(total=-1)
    with pytest.raises(ValueError, match="workers must be >= 1"):
        BatchProgress(total=1, workers=0)


def test_animated_output_contains_bar_counts_and_stats(term_console, buffer, clock):
    with BatchProgress(
        total=10,
        description="Warping",
        console=term_console,
        env={},
        time_source=clock,
    ) as p:
        for _ in range(4):
            clock.advance(2.0)
            p.advance()

    out = buffer.getvalue()
    assert "Warping" in out
    assert "4/10" in out
    assert "40.0%" in out
    assert "ETA" in out
    assert "0.50/s" in out
    assert ANSI.search(out), "an animated display should emit escape sequences"
    assert p.completed == 4


def test_summary_reports_exact_smoothed_numbers(term_console, clock):
    p = BatchProgress(
        total=10, description="Warping", console=term_console, env={}, time_source=clock
    )
    p.start()
    for _ in range(4):
        clock.advance(2.0)
        p.advance()
    p.stop()

    # Every interval was 2.0s, so the EWMA is exactly 2.0s/item regardless of alpha.
    assert p.summary() == "Warping: 4/10 (40.0%) elapsed 8.0s eta 12.0s 0.50 items/s"
    assert p.remaining == 6
    assert p.elapsed == pytest.approx(8.0)


def test_unknown_total_omits_percentage_and_eta(term_console, clock):
    p = BatchProgress(total=None, console=term_console, enabled=False, time_source=clock)
    p.start()
    clock.advance(1.0)
    p.advance()
    assert p.remaining is None
    summary = p.summary()
    assert "0/?" not in summary
    assert "1/?" in summary
    assert "eta" not in summary
    assert "%" not in summary
    p.stop()


def test_track_yields_everything_and_counts_it(term_console, clock):
    p = BatchProgress(total=3, console=term_console, env={}, time_source=clock)
    with p:
        assert list(p.track(iter(["a", "b", "c"]))) == ["a", "b", "c"]
    assert p.completed == 3


def test_track_starts_the_display_if_not_already_started(plain_console, clock):
    p = BatchProgress(total=2, console=plain_console, env={}, time_source=clock)
    assert list(p.track(range(2))) == [0, 1]
    assert p.completed == 2
    p.stop()


def test_advance_rejects_non_positive(term_console):
    p = BatchProgress(total=2, console=term_console, enabled=False)
    with pytest.raises(ValueError, match="n must be >= 1"):
        p.advance(0)


@pytest.mark.parametrize(
    "env",
    [
        {"CI": "true"},
        {"NO_COLOR": "1"},
        {"TERM": "dumb"},
    ],
)
def test_degraded_modes_emit_no_ansi(buffer, clock, env):
    console = Console(file=buffer, force_terminal=True, width=100)
    with BatchProgress(
        total=4,
        description="Reprojecting",
        console=console,
        env=env,
        time_source=clock,
        plain_interval=1.0,
    ) as p:
        for _ in range(4):
            clock.advance(2.0)
            p.advance()

    out = buffer.getvalue()
    assert ANSI.search(out) is None, f"escape sequences leaked: {out!r}"
    assert "Reprojecting: starting, 4 items" in out
    assert "Reprojecting: 4/4 (100.0%) elapsed 8.0s eta 0.0s 0.50 items/s [done]" in out
    assert p.animate is False
    assert p.fallback_reason


def test_non_tty_console_degrades(buffer, clock):
    console = Console(file=buffer, width=100)
    with BatchProgress(total=2, console=console, env={}, time_source=clock) as p:
        clock.advance(1.0)
        p.advance()
        clock.advance(1.0)
        p.advance()
    out = buffer.getvalue()
    assert ANSI.search(out) is None
    assert p.fallback_reason == "output is not a terminal"


def test_plain_interval_throttles_intermediate_lines(buffer, clock):
    console = Console(file=buffer, width=100)
    with BatchProgress(
        total=100, console=console, env={}, time_source=clock, plain_interval=5.0
    ) as p:
        for _ in range(10):
            clock.advance(1.0)
            p.advance()
    lines = [line for line in buffer.getvalue().splitlines() if line]
    # start line + two throttled updates (at t=5 and t=10) + final line
    assert len(lines) == 4
    assert lines[-1].endswith("[done]")


def test_failure_is_marked_in_the_plain_summary(buffer, clock):
    console = Console(file=buffer, width=100)
    with (
        pytest.raises(RuntimeError, match="boom"),
        BatchProgress(total=3, console=console, env={}, time_source=clock) as p,
    ):
        clock.advance(1.0)
        p.advance()
        raise RuntimeError("boom")
    assert "[failed]" in buffer.getvalue()
    assert p.completed == 1


def test_explicitly_disabled_still_counts_and_summarises(buffer, clock):
    console = Console(file=buffer, force_terminal=True, width=100)
    with BatchProgress(total=2, console=console, enabled=False, time_source=clock) as p:
        clock.advance(1.0)
        p.advance(2)
    assert p.fallback_reason == "explicitly disabled"
    assert "2/2 (100.0%)" in buffer.getvalue()
    assert ANSI.search(buffer.getvalue()) is None


def test_worker_table_is_rendered_when_workers_exceed_one(term_console, buffer, clock):
    with BatchProgress(total=4, workers=2, console=term_console, env={}, time_source=clock) as p:
        p.set_stage("worker-1", "warping tile-a")
        clock.advance(1.0)
        p.advance(worker="worker-1", stage="writing tile-a")
        clock.advance(1.0)
        p.advance(worker="worker-2", stage="warping tile-b")

    out = buffer.getvalue()
    assert "Worker" in out
    assert "worker-1" in out
    assert "writing tile-a" in out
    assert "warping tile-b" in out
    assert p.show_workers is True


def test_worker_table_can_be_forced_off(term_console, buffer, clock):
    with BatchProgress(
        total=1, workers=4, console=term_console, env={}, time_source=clock, show_workers=False
    ) as p:
        clock.advance(1.0)
        p.advance(worker="worker-1")
    assert "Worker" not in buffer.getvalue()


def test_drain_applies_queued_worker_events(term_console, clock):
    p = BatchProgress(total=4, workers=2, console=term_console, env={}, time_source=clock)
    q: queue.Queue[ProgressEvent] = queue.Queue()
    p.use_queue(q)
    with p:
        q.put(ProgressEvent(worker="w1", kind="stage", stage="warping"))
        assert p.drain() == 1
        assert p.completed == 0
        clock.advance(2.0)
        q.put(ProgressEvent(worker="w1", kind="advance", advance=2))
        q.put(ProgressEvent(worker="w2", kind="advance", advance=1))
        assert p.drain() == 2
    assert p.completed == 3


def test_drain_without_a_queue_is_a_no_op(term_console):
    p = BatchProgress(total=1, console=term_console, enabled=False)
    assert p.drain() == 0
    assert p.queue is None


def test_use_queue_rejects_replacing_a_manager_queue(term_console, monkeypatch):
    p = BatchProgress(total=1, console=term_console, enabled=False)

    class FakeManager:
        def Queue(self):
            return queue.Queue()

        def shutdown(self):
            self.stopped = True

    import multiprocessing

    manager = FakeManager()
    monkeypatch.setattr(multiprocessing, "Manager", lambda: manager)
    assert p.event_queue() is p.event_queue()
    with pytest.raises(RuntimeError, match="manager queue is already in use"):
        p.use_queue(queue.Queue())
    p.stop()
    assert manager.stopped is True
    assert p.queue is None


def test_start_and_stop_are_idempotent(term_console, clock):
    p = BatchProgress(total=1, console=term_console, env={}, time_source=clock)
    p.start()
    p.start()
    p.stop()
    p.stop()
    p.start()  # after stop, start does nothing
    assert p.completed == 0
