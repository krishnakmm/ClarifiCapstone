"""Deterministic financial math: the plan's known-good values,
edge cases, and invalid input."""
from __future__ import annotations

import math

import pytest

from src.utils.calculators import cagr, future_value, goal_simulation, projection_series, required_monthly_contribution


# --------------------------------------------------------------------------- known-good values


@pytest.mark.parametrize("args, expected", [
    ((1000, 0, 0.06, 10), 1819.40),
    ((0, 500, 0.07, 30), 609985.50),
    ((10000, 200, 0.05, 20), 109333.14),
    ((1000, 100, 0, 2), 3400.00),
])
def test_future_value_known_good(args, expected):
    assert round(future_value(*args), 2) == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize("args, expected", [
    ((50000, 5000, 0.05, 5), 640.87),
    ((12000, 0, 0, 1), 1000.00),
    ((1000, 5000, 0.05, 5), 0.00),       # the principal alone gets there: never below 0
])
def test_required_monthly_contribution_known_good(args, expected):
    assert round(required_monthly_contribution(*args), 2) == pytest.approx(expected, abs=0.005)


def test_cagr_known_good():
    assert cagr(100, 200, 10) == pytest.approx(0.0718, abs=0.00005)


# --------------------------------------------------------------------------- consistency


@pytest.mark.parametrize("principal, monthly, rate, years", [
    (5000, 640.87, 0.05, 5),
    (0, 500, 0.07, 30),
    (1000, 100, 0, 2),
    (2000, 250, 0.03, 1.5),   # a part year
])
def test_last_projection_balance_equals_future_value(principal, monthly, rate, years):
    rows = projection_series(principal, monthly, rate, years)
    assert rows[-1]["balance"] == pytest.approx(future_value(principal, monthly, rate, years))


def test_projection_rows_split_contributions_from_growth():
    rows = projection_series(5000, 100, 0.05, 3)
    assert [r["year"] for r in rows] == [1, 2, 3]
    assert [r["contributed"] for r in rows] == [6200, 7400, 8600]   # principal plus 12 × 100 a year
    for row in rows:
        assert row["growth"] == pytest.approx(row["balance"] - row["contributed"])
        assert row["growth"] > 0
    assert rows[0]["balance"] < rows[1]["balance"] < rows[2]["balance"]


def test_projection_part_year_gets_its_own_last_row():
    rows = projection_series(0, 100, 0, 1.5)
    assert [r["year"] for r in rows] == [1, 1.5]
    assert rows[-1]["contributed"] == 1800 and rows[-1]["growth"] == 0


def test_required_monthly_reaches_the_target_exactly():
    monthly = required_monthly_contribution(50000, 5000, 0.05, 5)
    assert future_value(5000, monthly, 0.05, 5) == pytest.approx(50000)


def test_zero_rate_is_plain_addition():
    assert future_value(0, 100, 0, 1) == 1200
    assert required_monthly_contribution(1200, 0, 0, 1) == 100


def test_cagr_handles_a_loss_and_no_change():
    assert cagr(200, 100, 1) == pytest.approx(-0.5)
    assert cagr(100, 100, 5) == 0


# --------------------------------------------------------------------------- invalid input


@pytest.mark.parametrize("years", [0, -1, 0.01, math.nan, math.inf, "5", True])
def test_bad_years_are_rejected(years):
    with pytest.raises(ValueError, match="years"):
        future_value(1000, 0, 0.05, years)
    with pytest.raises(ValueError, match="years"):
        required_monthly_contribution(1000, 0, 0.05, years)
    with pytest.raises(ValueError, match="years"):
        projection_series(1000, 0, 0.05, years)


@pytest.mark.parametrize("call, name", [
    (lambda: future_value(-1, 0, 0.05, 1), "principal"),
    (lambda: future_value(0, -5, 0.05, 1), "monthly"),
    (lambda: required_monthly_contribution(-100, 0, 0.05, 1), "target"),
    (lambda: required_monthly_contribution(100, math.nan, 0.05, 1), "principal"),
    (lambda: projection_series(0, -1, 0.05, 1), "monthly"),
    (lambda: future_value(0, 100, "5%", 1), "annual_rate"),
    (lambda: future_value(0, 100, -12, 1), "annual_rate"),
    (lambda: cagr(0, 100, 1), "begin"),
    (lambda: cagr(100, -1, 1), "end"),
    (lambda: cagr(100, 200, 0), "years"),
])
def test_bad_amounts_and_rates_are_rejected(call, name):
    with pytest.raises(ValueError, match=name):
        call()


# --------------------------------------------------------------------------- portfolio math

from src.utils.calculators import (  # noqa: E402
    allocation,
    diversification_score,
    equity_share,
    holding_value,
    portfolio_value,
    risk_profile,
    sector_concentration,
    weighted_expense_ratio,
)


def H(value, asset_class="us_equity", asset_type="fund", sector="", expense=None, quantity=None):
    """A holding worth ``value`` (price 1 unless a quantity is given)."""
    q = quantity if quantity is not None else value
    return {"quantity": q, "price": value / q, "asset_class": asset_class, "asset_type": asset_type,
            "sector": sector, "expense_ratio_pct": expense}


@pytest.mark.parametrize("holdings, expected", [
    ([H(100, asset_type="stock")], 0.0),                                      # 100% one stock
    ([H(100)], 50.0),                                                         # 100% one fund
    ([H(60), H(40, "bond")], 82.0),                                           # funds, 60/40
    ([H(50, asset_type="stock"), H(50, "bond")], 70.83),                      # half one stock, half bond fund
    ([H(25, c) for c in ("us_equity", "intl_equity", "bond", "real_estate")], 100.0),   # four classes, equal
])
def test_diversification_score_known_good(holdings, expected):
    assert round(diversification_score(holdings), 2) == pytest.approx(expected, abs=0.005)


def test_diversification_score_class_part_is_capped_at_its_half():
    five = [H(20, c) for c in ("us_equity", "intl_equity", "bond", "real_estate", "cash")]
    assert diversification_score(five) == 100.0   # 1 - 5 x 0.04 = 0.8 > 0.75, capped


def test_value_and_allocation():
    holdings = [H(300, quantity=3), H(100, "bond"), H(100, "cash", "cash")]
    assert holding_value(holdings[0]) == 300 and portfolio_value(holdings) == 500
    shares = allocation(holdings)
    assert list(shares) == ["us_equity", "bond", "cash"]          # largest first
    assert shares == pytest.approx({"us_equity": 60, "bond": 20, "cash": 20}) and sum(shares.values()) == pytest.approx(100)
    assert allocation(holdings, "asset_type") == pytest.approx({"fund": 80, "cash": 20})
    assert allocation([H(50, sector="Energy"), H(50)], "sector") == pytest.approx({"Energy": 50, "": 50})   # blank under ""


def test_weighted_expense_ratio_known_good_and_coverage():
    assert weighted_expense_ratio([H(60, expense=0.03), H(40, "bond", expense=0.05)]) == pytest.approx({"pct": 0.038, "coverage_pct": 100})
    # stocks and cash count as 0; a fund with no ratio is left out and lowers coverage
    result = weighted_expense_ratio([H(50, asset_type="stock"), H(25, expense=0.2), H(25, "bond")])
    assert result == pytest.approx({"pct": 0.2 * 25 / 75, "coverage_pct": 75})
    assert weighted_expense_ratio([H(10, "bond")]) == {"pct": None, "coverage_pct": 0.0}


@pytest.mark.parametrize("equity, expected", [
    (0, "conservative"), (39.9, "conservative"), (40, "balanced"), (70, "balanced"), (70.1, "growth"), (100, "growth"),
])
def test_risk_profile_boundaries(equity, expected):
    parts = ((equity * 0.5, "us_equity"), (equity * 0.5, "intl_equity"), (100 - equity, "bond"))
    holdings = [H(value, asset_class) for value, asset_class in parts if value]
    assert equity_share(holdings) == pytest.approx(equity)
    assert risk_profile(holdings) == expected


def test_real_estate_is_not_equity_for_the_risk_profile():
    assert risk_profile([H(80, "real_estate"), H(20, "bond")]) == "conservative"


@pytest.mark.parametrize("holdings, by_sector, known, flagged", [
    ([H(50, sector="Technology"), H(50)], {"Technology": 50}, 50, ["Technology"]),
    ([H(30, asset_type="stock", sector="Technology"), H(30, asset_type="stock", sector="Health Care"), H(40)],
     {"Technology": 30, "Health Care": 30}, 60, []),
    ([H(70, "bond"), H(30, "cash", "cash")], {}, 0, []),
])
def test_sector_concentration_known_good(holdings, by_sector, known, flagged):
    result = sector_concentration(holdings, 35)
    assert result["by_sector"] == pytest.approx(by_sector)
    assert result["known_pct"] == pytest.approx(known) and result["flagged"] == flagged


def test_sector_concentration_measures_equity_only_and_includes_real_estate():
    holdings = [H(40, asset_type="stock", sector="Energy"), H(10, "real_estate", "stock", "Real Estate"), H(50, "bond")]
    result = sector_concentration(holdings, 35)
    assert list(result["by_sector"]) == ["Energy", "Real Estate"]        # largest first; bonds ignored
    assert result["by_sector"] == pytest.approx({"Energy": 80, "Real Estate": 20})
    assert result["flagged"] == ["Energy"]
    assert sector_concentration([H(35, sector="Energy"), H(65)], 35)["flagged"] == []   # at the threshold: not above it


@pytest.mark.parametrize("fn", [allocation, weighted_expense_ratio, diversification_score, risk_profile])
def test_portfolio_math_rejects_empty_or_zero_value(fn):
    with pytest.raises(ValueError):
        fn([])
    with pytest.raises(ValueError):
        fn([{**H(1), "price": 0}])


# --------------------------------------------------------------------------- price trends

from src.utils.calculators import moving_average, price_trend  # noqa: E402

TREND_DAYS = ["2026-01-01", "2026-02-02", "2026-03-02", "2026-04-01", "2026-04-30"]


def test_price_trend_known_values():
    t = price_trend(TREND_DAYS, [100, 120, 90, 110, 130], 365)
    assert (t["start"], t["end"], t["change_pct"], t["direction"]) == (100, 130, 30, "up")
    assert (t["high"], t["high_day"], t["low"], t["low_day"]) == (130, "2026-04-30", 90, "2026-03-02")
    assert t["largest_drop_pct"] == 25 and t["first_index"] == 0 and not t["covers_span"]


def test_price_trend_starts_at_the_last_close_before_the_period():
    t = price_trend(TREND_DAYS, [100, 120, 90, 110, 130], 30)        # 30 days back is 2026-03-31, no price that day
    assert t["start_day"] == "2026-03-02" and t["covers_span"] and t["largest_drop_pct"] == 0
    assert price_trend(TREND_DAYS, [100, 120, 90, 110, 130], 1)["start_day"] == "2026-04-01"


@pytest.mark.parametrize("end, direction", [(100.9, "flat"), (99.1, "flat"), (101, "up"), (99, "down")])
def test_price_trend_direction(end, direction):
    assert price_trend(TREND_DAYS[:2], [100, end], 365)["direction"] == direction


def test_price_trend_and_average_edge_cases():
    assert price_trend(["2026-01-01"], [5], 30) is None
    with pytest.raises(ValueError):
        price_trend(TREND_DAYS, [1, 2], 30)
    assert moving_average([1, 2, 3, 4], 2) == [None, 1.5, 2.5, 3.5]
    with pytest.raises(ValueError):
        moving_average([1], 0)


# --------------------------------------------------------------------------- comparing tickers

from src.utils.calculators import rebased_comparison  # noqa: E402


def test_rebased_comparison_starts_every_series_at_100_on_shared_days():
    a = (["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"], [50.0, 55.0, 60.0, 45.0])
    b = (["2026-01-02", "2026-01-06", "2026-01-07"], [200.0, 210.0, 220.0])   # no price on the 5th
    c = rebased_comparison({"A": a, "B": b}, 365)
    assert c["days"] == ["2026-01-02", "2026-01-06", "2026-01-07"]
    assert c["series"]["A"] == pytest.approx([100, 120, 90]) and c["series"]["B"] == pytest.approx([100, 105, 110])
    assert c["change_pct"] == pytest.approx({"A": -10, "B": 10}) and not c["covers_span"]   # a week is not a year


def test_rebased_comparison_uses_the_period_and_needs_two_symbols_and_days():
    days = ["2026-01-02", "2026-03-02", "2026-04-01"]
    c = rebased_comparison({"A": (days, [10.0, 20.0, 30.0]), "B": (days, [5.0, 5.0, 10.0])}, 30)
    assert c["start_day"] == "2026-03-02" and c["series"]["A"] == pytest.approx([100, 150])
    assert rebased_comparison({"A": (days, [1.0, 2.0, 3.0])}, 30) is None
    assert rebased_comparison({"A": (days[:1], [1.0]), "B": (days[:1], [2.0])}, 30) is None


# --------------------------------------------------------------------------- deeper portfolio metrics

from src.utils.calculators import (  # noqa: E402
    concentration_flags, month_end_closes, portfolio_growth, portfolio_monthly_returns, sharpe_ratio, volatility)

PLAN_RETURNS = [.02, -.01, .03, 0, .01, -.02]


def test_volatility_and_sharpe_known_good_values_from_the_plan():
    assert volatility(PLAN_RETURNS) == pytest.approx(0.0648, abs=5e-5)
    assert sharpe_ratio(PLAN_RETURNS, risk_free=0.03) == pytest.approx(0.4629, abs=5e-5)


@pytest.mark.parametrize("returns", [[], [0.05], [0.01, 0.01, 0.01]])
def test_volatility_and_sharpe_need_two_returns_that_vary(returns):
    assert volatility(returns) is None and sharpe_ratio(returns) is None


def test_portfolio_monthly_returns_at_fixed_weights_with_cash_at_zero():
    days = ["2026-01-30", "2026-02-27", "2026-03-31"]
    histories = {"A": (days, [100.0, 110.0, 99.0]), "B": (["2026-01-15", *days], [1.0, 50.0, 50.0, 55.0])}
    r = portfolio_monthly_returns(histories, {"A": 30, "B": 30, "GONE": 20}, steady={"CASH": 20})
    # Feb: (30 × 10% + 30 × 0% + 20 × 0%) / 80; Mar: (30 × -10% + 30 × 10%) / 80
    assert r["returns"] == pytest.approx([3 / 80, 0.0]) and r["months"] == ["2026-02", "2026-03"]
    assert (r["start_day"], r["end_day"], r["coverage_pct"], r["tickers"]) == ("2026-01-30", "2026-03-31", 80.0, ["A", "B"])
    assert month_end_closes(["2026-01-15"] + days[:1], [1.0, 2.0]) == {"2026-01": ("2026-01-30", 2.0)}
    assert portfolio_monthly_returns({"A": (days[:1], [1.0])}, {"A": 1}) is None
    assert portfolio_monthly_returns({}, {"A": 1}) is None


def test_portfolio_growth_keeps_the_weights_fixed_each_day():
    days = ["2026-01-01", "2026-01-02", "2026-01-03"]
    histories = {"A": (days, [100.0, 110.0, 99.0]), "B": (["2025-12-31", *days], [9.0, 50.0, 50.0, 55.0])}
    shared, values = portfolio_growth(histories, {"A": 30, "B": 30, "GONE": 20}, steady={"CASH": 20})
    # Day 2: (30 × 10%) / 80 = 3.75%; day 3: (30 × -10% + 30 × 10%) / 80 = 0
    assert shared == days and values == pytest.approx([100, 103.75, 103.75])
    assert portfolio_growth({"A": (days[:1], [1.0])}, {"A": 1}) is None
    assert portfolio_growth({}, {"A": 1}, {"CASH": 5}) is None


def test_concentration_flags_single_stocks_above_20_and_funds_above_0_75():
    holdings = [
        {"ticker": "NVDA", "quantity": 21, "price": 1, "asset_type": "stock"},
        {"ticker": "AAPL", "quantity": 20, "price": 1, "asset_type": "stock"},     # exactly 20%: not above
        {"ticker": "ARKK", "quantity": 30, "price": 1, "asset_type": "fund", "expense_ratio_pct": 0.75},
        {"ticker": "AGTHX", "quantity": 29, "price": 1, "asset_type": "fund", "expense_ratio_pct": 0.76},
    ]
    flags = concentration_flags(holdings)
    assert [s["ticker"] for s in flags["stocks"]] == ["NVDA"] and flags["stocks"][0]["pct"] == 21
    assert flags["funds"] == [{"ticker": "AGTHX", "expense_ratio_pct": 0.76}]


# --------------------------------------------------------------------------- goal scenarios

from src.utils.calculators import months_to_reach, todays_money  # noqa: E402


def test_months_to_reach_matches_future_value():
    months = months_to_reach(10000, 0, 400, 0.05, 50)
    assert future_value(0, 400, 0.05, months / 12) >= 10000 > future_value(0, 400, 0.05, (months - 1) / 12)
    assert months_to_reach(10000, 0, 500, 0.0, 50) == 20 and months_to_reach(100, 200, 0, 0.05, 1) == 0
    assert months_to_reach(1e9, 0, 10, 0.05, 50) is None


def test_todays_money_discounts_by_inflation():
    assert todays_money(10000, 10, 0.03) == pytest.approx(7440.94, abs=0.01)
    assert todays_money(500, 0, 0.03) == 500
    with pytest.raises(ValueError):
        todays_money(1, 1, -0.01)


# --------------------------------------------------------------------------- goal simulation


def test_goal_simulation_is_repeatable_and_has_a_band_for_each_year():
    first = goal_simulation(50000, 1000, 700, 0.05, 0.10, 5)
    assert first == goal_simulation(50000, 1000, 700, 0.05, 0.10, 5) != goal_simulation(50000, 1000, 700, 0.05, 0.10, 5, seed=8)
    assert [b["year"] for b in first["bands"]] == [0, 1, 2, 3, 4, 5]
    assert first["bands"][0]["low"] == first["bands"][0]["high"] == 1000
    assert all(b["low"] < b["middle"] < b["high"] for b in first["bands"][1:])


def test_goal_simulation_without_swings_is_the_fixed_projection():
    monthly = required_monthly_contribution(50000, 5000, 0.05, 5)
    found = goal_simulation(50000, 5000, monthly, 0.05, 0, 5, paths=3)
    assert found["chance"] == 1 and goal_simulation(50001, 5000, monthly, 0.05, 0, 5, paths=3)["chance"] == 0
    assert found["bands"][-1]["low"] == pytest.approx(50000) == found["bands"][-1]["high"]


def test_goal_simulation_matches_the_lognormal_result():
    """One lump sum has a known answer: ln(balance) is normal, so the median and the chance can be worked out."""
    rate, vol, years = 0.06, 0.15, 10
    s2 = math.log1p((vol / math.sqrt(12) / (1 + rate / 12)) ** 2)
    mean, sd = 120 * (math.log1p(rate / 12) - s2 / 2), math.sqrt(120 * s2)
    found = goal_simulation(1500, 1000, 0, rate, vol, years, paths=40000)
    assert found["bands"][-1]["middle"] == pytest.approx(1000 * math.exp(mean), rel=0.02)
    assert found["chance"] == pytest.approx(0.5 * math.erfc((math.log(1.5) - mean) / sd / math.sqrt(2)), abs=0.01)


def test_goal_simulation_saving_more_helps_and_bigger_swings_widen_the_range():
    base = goal_simulation(50000, 0, 735, 0.05, 0.10, 5)
    assert goal_simulation(50000, 0, 900, 0.05, 0.10, 5)["chance"] > base["chance"]
    wide = goal_simulation(50000, 0, 735, 0.05, 0.20, 5)["bands"][-1]
    assert wide["low"] < base["bands"][-1]["low"] and wide["high"] > base["bands"][-1]["high"] and wide["low"] > 0


@pytest.mark.parametrize("bad", [-0.1, float("nan"), "high"])
def test_goal_simulation_rejects_a_bad_volatility(bad):
    with pytest.raises(ValueError, match="volatility"):
        goal_simulation(1000, 0, 10, 0.05, bad, 5)
