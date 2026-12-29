"""Timing helpers for the performance tests.

:func:`measure` times one call repeatedly and reports the median and 95th percentile; :func:`throughput` makes many
calls from parallel workers and reports calls per second. Every result is kept in :data:`RESULTS`, which
``conftest.py`` prints as a table at the end of the run.
"""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

RESULTS: list[Timing | Throughput] = []


def percentile(values: list[float], pct: float) -> float:
    """The nearest-rank percentile: the smallest value with at least ``pct`` percent of values at or below it."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0 < pct <= 100:
        raise ValueError(f"pct must be in (0, 100], got {pct}")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(pct / 100 * len(ordered))) - 1]


@dataclass(frozen=True)
class Timing:
    name: str
    n: int
    p50: float
    p95: float
    max: float
    budget: float | None = None   # p95 budget, in ms

    @property
    def ok(self) -> bool:
        return self.budget is None or self.p95 <= self.budget

    def line(self) -> str:
        budget = f"  budget p95 {self.budget:g} ms" if self.budget is not None else ""
        return (f"{self.name}: n={self.n}  p50 {self.p50:.1f} ms  p95 {self.p95:.1f} ms  max {self.max:.1f} ms"
                f"{budget}  {'ok' if self.ok else 'OVER BUDGET'}")


@dataclass(frozen=True)
class Throughput:
    name: str
    calls: int
    workers: int
    seconds: float
    errors: int

    @property
    def per_second(self) -> float:
        return self.calls / self.seconds if self.seconds else float("inf")

    @property
    def ok(self) -> bool:
        return self.errors == 0

    def line(self) -> str:
        return (f"{self.name}: {self.calls} calls, {self.workers} workers, {self.seconds:.2f} s  "
                f"{self.per_second:.1f}/s  errors {self.errors}  {'ok' if self.ok else 'ERRORS'}")


def measure(name: str, fn: Callable[[], object], iterations: int, warmup: int = 1,
            budget: float | None = None) -> Timing:
    """Call ``fn`` ``warmup`` times untimed, then ``iterations`` times timed; record and return the timing."""
    if iterations < 1:
        raise ValueError(f"iterations must be 1 or more, got {iterations}")
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iterations):
        started = time.perf_counter()
        fn()
        times.append((time.perf_counter() - started) * 1000)
    result = Timing(name, len(times), statistics.median(times), percentile(times, 95), max(times), budget)
    RESULTS.append(result)
    return result


def throughput(name: str, fn: Callable[[int], bool], calls: int, workers: int) -> Throughput:
    """Call ``fn(i)`` for ``i`` in ``range(calls)`` from ``workers`` threads; ``fn`` returns True on success. An
    exception in ``fn`` isn't caught: it fails the test, rather than counting as a slow success."""
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(fn, range(calls)))
    result = Throughput(name, calls, workers, time.perf_counter() - started, sum(1 for ok in outcomes if not ok))
    RESULTS.append(result)
    return result
