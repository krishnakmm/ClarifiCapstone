"""Do the calculators give the plan's known-good numbers? Offline; must score 100%.

One named table of known-good values: portfolio math, goal math
and past risk. Every figure an answer quotes comes from these functions, never from the LLM,
so a wrong number here is a wrong number in front of the user. The unit tests in
``tests/test_calculators.py`` check edge cases and bad input; this eval is the scored gate.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import pytest

from src.core.config import get_settings
from src.utils.calculators import (
    cagr,
    diversification_score,
    future_value,
    required_monthly_contribution,
    sector_concentration,
    sharpe_ratio,
    volatility,
    weighted_expense_ratio,
)

THRESHOLD = 1.0   # a wrong figure is never acceptable


def H(value: float, asset_class: str = "us_equity", asset_type: str = "fund", sector: str = "",
      expense: float | None = None) -> dict:
    """A holding worth ``value`` (quantity ``value``, price 1)."""
    return {"quantity": value, "price": 1.0, "asset_class": asset_class, "asset_type": asset_type,
            "sector": sector, "expense_ratio_pct": expense}


class Case(NamedTuple):
    step: str
    name: str
    got: Callable[[], Any]
    expected: Any
    tolerance: float = 0.005     # for numbers: within half a cent, or half a hundredth of a point


def sectors(holdings: list[dict]) -> Callable[[], dict]:
    def run() -> dict:
        result = sector_concentration(holdings, get_settings().portfolio_sector_concentration_pct)
        return {"by_sector": {k: round(v, 2) for k, v in result["by_sector"].items()},
                "known_pct": round(result["known_pct"], 2), "flagged": result["flagged"]}
    return run


PLAN_RETURNS = [0.02, -0.01, 0.03, 0, 0.01, -0.02]

CASES: tuple[Case, ...] = (
    # portfolio math
    Case("2.3", "score: 100% one stock", lambda: diversification_score([H(100, asset_type="stock")]), 0.0),
    Case("2.3", "score: 100% one fund", lambda: diversification_score([H(100)]), 50.0),
    Case("2.3", "score: funds, 60% US equity / 40% bonds", lambda: diversification_score([H(60), H(40, "bond")]), 82.0),
    Case("2.3", "score: 50% one stock / 50% bond fund",
         lambda: diversification_score([H(50, asset_type="stock"), H(50, "bond")]), 70.83),
    Case("2.3", "score: four funds in four classes, equal weight",
         lambda: diversification_score([H(25, c) for c in ("us_equity", "intl_equity", "bond", "real_estate")]), 100.0),
    Case("2.3", "expense ratio: 60% at 0.03, 40% at 0.05",
         lambda: weighted_expense_ratio([H(60, expense=0.03), H(40, "bond", expense=0.05)])["pct"], 0.038, 0.00005),
    Case("2.3", "sectors: 50% XLK, 50% VTI", sectors([H(50, sector="Technology"), H(50)]),
         {"by_sector": {"Technology": 50.0}, "known_pct": 50.0, "flagged": ["Technology"]}),
    Case("2.3", "sectors: 30% Technology stocks, 30% Health Care stocks, 40% VTI",
         sectors([H(30, asset_type="stock", sector="Technology"), H(30, asset_type="stock", sector="Health Care"), H(40)]),
         {"by_sector": {"Technology": 30.0, "Health Care": 30.0}, "known_pct": 60.0, "flagged": []}),
    Case("2.3", "sectors: only bond funds and cash", sectors([H(70, "bond"), H(30, "cash", "cash")]),
         {"by_sector": {}, "known_pct": 0.0, "flagged": []}),
    # goal math
    Case("2.5", "future_value(1000, 0, 0.06, 10)", lambda: future_value(1000, 0, 0.06, 10), 1819.40),
    Case("2.5", "future_value(0, 500, 0.07, 30)", lambda: future_value(0, 500, 0.07, 30), 609985.50),
    Case("2.5", "future_value(10000, 200, 0.05, 20)", lambda: future_value(10000, 200, 0.05, 20), 109333.14),
    Case("2.5", "future_value(1000, 100, 0, 2)", lambda: future_value(1000, 100, 0, 2), 3400.00),
    Case("2.5", "required_monthly_contribution(50000, 5000, 0.05, 5)",
         lambda: required_monthly_contribution(50000, 5000, 0.05, 5), 640.87),
    Case("2.5", "required_monthly_contribution(12000, 0, 0, 1)", lambda: required_monthly_contribution(12000, 0, 0, 1), 1000.00),
    Case("2.5", "required_monthly_contribution(1000, 5000, 0.05, 5)",
         lambda: required_monthly_contribution(1000, 5000, 0.05, 5), 0.00),
    Case("2.5", "cagr(100, 200, 10)", lambda: cagr(100, 200, 10), 0.0718, 0.00005),
    # past risk, from monthly returns and a 3% risk-free rate
    Case("3.4", "volatility of the plan's monthly returns", lambda: volatility(PLAN_RETURNS), 0.0648, 0.00005),
    Case("3.4", "Sharpe ratio of the plan's monthly returns", lambda: sharpe_ratio(PLAN_RETURNS, risk_free=0.03),
         0.4629, 0.00005),
)


def matches(case: Case, got: Any) -> bool:
    if isinstance(case.expected, float):
        return isinstance(got, (int, float)) and abs(got - case.expected) <= case.tolerance
    return got == case.expected


def test_every_known_good_value_matches():
    misses = []
    for case in CASES:
        got = case.got()
        if not matches(case, got):
            misses.append(case)
            print(f"  MISSED step {case.step} {case.name}: expected {case.expected!r}, got {got!r}")
    score = 1 - len(misses) / len(CASES)
    print(f"  {len(CASES) - len(misses)} of {len(CASES)} known-good values match ({score:.0%})")
    assert score >= THRESHOLD


@pytest.mark.parametrize("step, at_least", [("2.3", 9), ("2.5", 8), ("3.4", 2)])
def test_every_plan_table_is_in_the_eval(step, at_least):
    assert sum(case.step == step for case in CASES) >= at_least
