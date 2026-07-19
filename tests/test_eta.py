"""Exact, hand-computed checks of the EWMA ETA model."""

from __future__ import annotations

import pytest

from typer_rich_progress import EtaEstimator


def test_rejects_out_of_range_alpha():
    with pytest.raises(ValueError, match="alpha must be in"):
        EtaEstimator(alpha=0.0)
    with pytest.raises(ValueError, match="alpha must be in"):
        EtaEstimator(alpha=1.5)


def test_no_estimate_before_any_completion():
    est = EtaEstimator(alpha=0.5, start=0.0)
    assert est.seconds_per_item is None
    assert est.items_per_second is None
    assert est.eta_seconds(10) is None
    assert est.completed == 0


def test_cold_start_equals_first_interval_exactly():
    """Bias correction must make the very first estimate the first observed interval."""
    est = EtaEstimator(alpha=0.15, start=100.0)
    est.record(102.5)
    assert est.seconds_per_item == pytest.approx(2.5)
    assert est.items_per_second == pytest.approx(0.4)
    assert est.eta_seconds(4) == pytest.approx(10.0)


def test_matches_hand_computed_recurrence():
    """s_n = a*d_n + (1-a)*s_(n-1), corrected by 1 - (1-a)^n."""
    alpha = 0.5
    est = EtaEstimator(alpha=alpha, start=0.0)
    intervals = [4.0, 2.0, 1.0]
    now = 0.0
    for d in intervals:
        now += d
        est.record(now)

    s = 0.0
    for d in intervals:
        s = alpha * d + (1 - alpha) * s
    expected = s / (1 - (1 - alpha) ** len(intervals))

    assert est.seconds_per_item == pytest.approx(expected)
    assert est.seconds_per_item == pytest.approx(1.7142857142857142)
    assert est.completed == 3


def test_reacts_when_the_job_suddenly_slows_down():
    """A naive total/elapsed average would still be optimistic here; the EWMA must not be."""
    est = EtaEstimator(alpha=0.5, start=0.0)
    now = 0.0
    for _ in range(20):  # twenty fast items
        now += 1.0
        est.record(now)
    fast = est.seconds_per_item
    assert fast == pytest.approx(1.0, abs=1e-6)

    for _ in range(5):  # then five slow ones
        now += 10.0
        est.record(now)

    naive = now / 25
    assert est.seconds_per_item is not None
    assert est.seconds_per_item > naive
    assert est.seconds_per_item == pytest.approx(9.71875, rel=1e-6)


def test_batched_advance_is_split_into_equal_intervals():
    batched = EtaEstimator(alpha=0.5, start=0.0)
    batched.record(4.0, advance=4)

    single = EtaEstimator(alpha=0.5, start=0.0)
    for t in (1.0, 2.0, 3.0, 4.0):
        single.record(t)

    assert batched.completed == single.completed == 4
    assert batched.seconds_per_item == pytest.approx(single.seconds_per_item)


def test_zero_and_negative_intervals_are_clamped():
    est = EtaEstimator(alpha=0.5, start=10.0)
    est.record(5.0)  # a clock that went backwards
    assert est.seconds_per_item == pytest.approx(0.0)
    assert est.items_per_second is None
    assert est.eta_seconds(3) is None


def test_eta_is_zero_when_nothing_remains():
    est = EtaEstimator(alpha=0.5, start=0.0)
    est.record(1.0)
    assert est.eta_seconds(0) == 0.0
    assert est.eta_seconds(-5) == 0.0


def test_record_rejects_non_positive_advance():
    est = EtaEstimator()
    with pytest.raises(ValueError, match="advance must be >= 1"):
        est.record(1.0, advance=0)


def test_reset_clears_history():
    est = EtaEstimator(alpha=0.5, start=0.0)
    est.record(5.0)
    est.reset(100.0)
    assert est.completed == 0
    assert est.seconds_per_item is None
    est.record(101.0)
    assert est.seconds_per_item == pytest.approx(1.0)
