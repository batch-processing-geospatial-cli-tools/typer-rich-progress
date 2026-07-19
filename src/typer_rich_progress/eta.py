"""Smoothed ETA and throughput estimation.

Plain ``rich.progress`` estimates the remaining time from ``elapsed / completed``
extrapolated over the remaining items. That is an *average over the whole run*, which is
the wrong model for batch jobs whose per-item cost varies by orders of magnitude — a
folder of rasters where the first hundred tiles are 2 MB and the next hundred are 2 GB
will report an ETA that is confidently, uselessly wrong for the entire second half.

This module instead tracks an exponentially-weighted moving average (EWMA) of the recent
*wall-clock interval between completions*, so the estimate follows the job as its speed
changes. The reasoning behind the model is discussed in more depth in the guide
"Estimating ETA for Long-Running Raster Batch Jobs" on batch-processing.com.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["EtaEstimator"]


@dataclass
class EtaEstimator:
    """Exponentially-weighted estimator of seconds-per-item, throughput and ETA.

    The estimator is fed the wall-clock timestamp of every completion. It does not care
    how long an individual worker took: what it measures is the interval between items
    arriving back at the parent process, which already accounts for the level of
    parallelism. Feeding it worker-side durations instead would over-estimate the ETA by
    roughly the worker count.

    The recurrence is the standard EWMA with zero initialisation and bias correction::

        s_0 = 0
        s_n = alpha * d_n + (1 - alpha) * s_(n-1)
        mean_n = s_n / (1 - (1 - alpha) ** n)

    where ``d_n`` is the interval that item *n* took. The bias correction is what makes
    the cold start behave: without it ``s_1 = alpha * d_1`` badly under-estimates the
    first interval, whereas the corrected value is exactly ``d_1``. From there the
    estimate converges on the true recent mean with an effective window of roughly
    ``1 / alpha`` items.

    Args:
        alpha: Smoothing factor in ``(0, 1]``. Larger reacts faster to a change in speed
            but is noisier; the default of ``0.15`` corresponds to an effective window of
            about seven items.
        start: Monotonic timestamp the job began at. The first recorded interval is
            measured from here, so start-up cost is attributed to the first item.
    """

    alpha: float = 0.15
    start: float = 0.0
    _last: float = field(init=False, default=0.0)
    _sum: float = field(init=False, default=0.0)
    _decay: float = field(init=False, default=1.0)
    _count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        self._last = self.start

    @property
    def completed(self) -> int:
        """Number of items recorded so far."""
        return self._count

    def reset(self, start: float) -> None:
        """Discard all history and restart the clock at ``start``."""
        self._last = self.start = start
        self._sum = 0.0
        self._decay = 1.0
        self._count = 0

    def record(self, now: float, advance: int = 1) -> None:
        """Record ``advance`` completions observed at monotonic timestamp ``now``.

        A batch of ``advance`` items completing at the same instant is treated as
        ``advance`` equal intervals, which keeps the estimator well behaved when a caller
        reports progress in chunks rather than one item at a time.

        Raises:
            ValueError: If ``advance`` is not positive.
        """
        if advance < 1:
            raise ValueError(f"advance must be >= 1, got {advance}")
        elapsed = max(now - self._last, 0.0)
        per_item = elapsed / advance
        for _ in range(advance):
            self._sum = self.alpha * per_item + (1.0 - self.alpha) * self._sum
            self._decay *= 1.0 - self.alpha
            self._count += 1
        self._last = now

    @property
    def seconds_per_item(self) -> float | None:
        """Bias-corrected EWMA of the interval between completions, or ``None``.

        Returns ``None`` until at least one item has been recorded, because there is
        genuinely no information to extrapolate from before then — callers should show
        a placeholder rather than invent a number.
        """
        if self._count == 0:
            return None
        correction = 1.0 - self._decay
        if correction <= 0.0:  # pragma: no cover - unreachable for alpha in (0, 1]
            return None
        return self._sum / correction

    @property
    def items_per_second(self) -> float | None:
        """Smoothed throughput, or ``None`` if unknown or instantaneous."""
        spi = self.seconds_per_item
        if spi is None or spi <= 0.0:
            return None
        return 1.0 / spi

    def eta_seconds(self, remaining: int) -> float | None:
        """Estimated seconds until ``remaining`` further items have completed.

        Returns ``0.0`` when nothing is left, and ``None`` while the estimate would be
        pure guesswork (no completions yet, or completions so fast the interval rounds to
        zero).
        """
        if remaining <= 0:
            return 0.0
        spi = self.seconds_per_item
        if spi is None or spi <= 0.0:
            return None
        return spi * remaining
