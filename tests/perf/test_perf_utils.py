"""The performance tests' timing helpers. These run in the normal suite; the timed tests don't."""
from __future__ import annotations

import pytest

from tests.perf import perf_utils
from tests.perf.perf_utils import Throughput, Timing, measure, percentile, throughput


def test_percentile_is_the_nearest_rank():
    values = [float(v) for v in range(1, 21)]
    assert percentile(values, 95) == 19 and percentile(values, 50) == 10 and percentile(values, 100) == 20
    assert percentile([7.0], 95) == 7


@pytest.mark.parametrize("values, pct", [([], 95), ([1.0], 0), ([1.0], 101)])
def test_percentile_refuses_what_it_cant_answer(values, pct):
    with pytest.raises(ValueError):
        percentile(values, pct)


def test_measure_times_each_call_after_the_warmup_and_records_it(monkeypatch):
    calls = []
    ticks = iter([0.0, 0.010, 0.010, 0.030])                 # two calls: 10 ms and 20 ms
    monkeypatch.setattr(perf_utils.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(perf_utils, "RESULTS", [])
    timing = measure("step", lambda: calls.append(1), iterations=2, warmup=1, budget=15)
    assert len(calls) == 3 and timing.n == 2
    assert timing.p50 == pytest.approx(15) and timing.p95 == pytest.approx(20) and timing.max == pytest.approx(20)
    assert not timing.ok and "OVER BUDGET" in timing.line() and perf_utils.RESULTS == [timing]
    with pytest.raises(ValueError):
        measure("none", lambda: None, iterations=0)


def test_a_timing_without_a_budget_is_ok():
    timing = Timing("step", 1, 5.0, 5.0, 5.0)
    assert timing.ok and "budget" not in timing.line() and timing.line().endswith("ok")


def test_throughput_counts_failures_and_calls_per_second(monkeypatch):
    monkeypatch.setattr(perf_utils, "RESULTS", [])
    result = throughput("calls", lambda i: i != 3, calls=6, workers=2)
    assert (result.calls, result.workers, result.errors) == (6, 2, 1) and not result.ok
    assert "ERRORS" in result.line() and perf_utils.RESULTS == [result]
    assert Throughput("x", 4, 1, 2.0, 0).per_second == 2 and Throughput("x", 4, 1, 0.0, 0).per_second == float("inf")
    assert Throughput("x", 4, 1, 2.0, 0).line().endswith("ok")


def test_the_budgets_have_defaults_and_read_config_yaml(tmp_path):
    from src.core.config import load_settings

    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    s = load_settings(environ={}, config_path=path, env_file=None)
    assert (s.perf_iterations, s.perf_workers, s.perf_search_p95_ms, s.perf_turn_p95_ms) == (20, 4, 50, 250)
    path.write_text("perf: {iterations: 5, workers: 2, search_p95_ms: 10.5, turn_p95_ms: 100}\n", encoding="utf-8")
    s = load_settings(environ={}, config_path=path, env_file=None)
    assert (s.perf_iterations, s.perf_workers, s.perf_search_p95_ms, s.perf_turn_p95_ms) == (5, 2, 10.5, 100)
