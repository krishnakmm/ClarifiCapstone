"""Deeper portfolio metrics: live prices, volatility, the Sharpe ratio, concentration
flags and the comparison with the sample mixes. Prices come from the test quote and history files (mock mode)."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.agents import portfolio as pf
from src.agents.portfolio import PortfolioAgent
from src.data import market_api

TEST_PROFILE = {"name": "Sam", "knowledge_level": "beginner", "risk_tolerance": "balanced", "goals": [], "source": "profile"}


def holding(ticker, quantity, price, asset_type="stock", asset_class="us_equity", **extra):
    return {"ticker": ticker, "name": ticker, "quantity": quantity, "price": price, "value": quantity * price,
            "asset_type": asset_type, "asset_class": asset_class, "sector": None, "expense_ratio_pct": None, **extra}


PORTFOLIO = {"name": "Mine", "source": "manual", "holdings": [
    holding("AAPL", 10, 200.0), holding("SPY", 5, 500.0, "fund", expense_ratio_pct=0.09),
    holding("ZZZZ", 1, 100.0), holding("CASH", 1000, 1.0, "cash", "cash")]}


def test_risk_figures_state_their_period_coverage_and_assumptions():
    r = pf.risk_figures(PORTFOLIO)
    assert r["volatility_pct"] > 0 and r["sharpe"] is not None and r["months"] >= 11
    assert r["missing"] == ["ZZZZ"] and 98 < r["coverage_pct"] < 99         # ZZZZ has no prices: re-weighted
    text = "\n".join(pf.risk_explanations(r))
    assert f"{r['months']} monthly returns, {r['start_day']} to {r['end_day']}" in text
    assert "today's weights" in text and "cash earning 0%" in text and "3% safe rate" in text and "ZZZZ" in text
    assert "should" not in text.lower() and "sell" not in text.lower()
    assert "Volatility:" in pf.risk_facts(r)


def test_risk_figures_are_set_beside_an_s_and_p_500_fund_over_the_same_days():
    r = pf.risk_figures(PORTFOLIO)
    b, lines = r["benchmark"], r["comparison"]
    assert list(lines["series"]) == [pf.OWN_NAME, pf.BENCHMARK_NAME] and lines["start_day"] == r["start_day"]
    assert lines["change_pct"][pf.OWN_NAME] == pytest.approx(r["change_pct"])
    assert lines["change_pct"][pf.BENCHMARK_NAME] == pytest.approx(b["change_pct"])
    text = "\n".join(pf.risk_explanations(r))
    assert f"{r['change_pct']:+.1f}% against {b['change_pct']:+.1f}%" in text and "not a target" in text and "Largest drop" in text
    assert f"{b['largest_drop_pct']:.1f}% for an S&P 500 fund (SPY)" in pf.risk_facts(r)


def test_a_portfolio_of_only_the_benchmark_matches_it():
    r = pf.risk_figures({"holdings": [holding("SPY", 3, 500.0, "fund")]})
    for figure in ("volatility_pct", "sharpe", "change_pct", "largest_drop_pct"):
        assert r[figure] == pytest.approx(r["benchmark"][figure])


@pytest.mark.parametrize("kept", [0, 60])   # no prices at all, or too few to cover the portfolio's months
def test_risk_figures_without_the_benchmark_say_so(monkeypatch, kept):
    real = market_api.get_history

    def history(symbol, holding=False):
        found = real(symbol, holding=holding)
        if symbol != pf.BENCHMARK:
            return found
        if not kept:
            raise market_api.HistoryUnavailable(symbol, "no prices")
        return {**found, "days": found["days"][-kept:], "closes": found["closes"][-kept:]}

    monkeypatch.setattr(market_api, "get_history", history)
    r = pf.risk_figures({"holdings": [holding("AAPL", 1, 200.0)]})
    assert r["volatility_pct"] > 0 and r["largest_drop_pct"] >= 0 and r["benchmark"] is None and r["comparison"] is None
    assert "Comparison with an S&P 500 fund (SPY): not available" in "\n".join(pf.risk_explanations(r))
    assert "S&P" not in pf.risk_facts(r)


def test_risk_figures_without_prices_are_not_available():
    r = pf.risk_figures({"holdings": [holding("ZZZZ", 1, 10.0)]})
    assert r["volatility_pct"] is None and r["sharpe"] is None and r["months"] == 0
    assert "not available" in pf.risk_explanations(r)[0] and "not available" in pf.risk_facts(r)


def test_flags_are_explained_without_telling_the_user_to_sell():
    p = {"holdings": [holding("NVDA", 30, 10.0), holding("AGTHX", 70, 10.0, "fund", expense_ratio_pct=0.62),
                      holding("ARKK", 10, 10.0, "fund", expense_ratio_pct=0.75 + 0.01)]}
    text = "\n".join(pf.analyze_portfolio(p)["insights"])
    assert "Single stock above 20%: NVDA is 27% of the portfolio" in text and "Largest holding" not in text
    assert "Fund fee above 0.75%: ARKK charges 0.76% a year" in text and "$76 for every $10,000" in text
    assert "AGTHX charges" not in text
    for word in ("sell", "should", "recommend"):
        assert word not in text.lower()


def test_the_mix_is_compared_with_the_three_sample_profiles():
    rows = pf.profile_comparison(pf.analyze_portfolio(pf.load_sample("big_tech_concentrated")))
    assert set(rows[0]) == {"asset_class", "yours", "Conservative", "Balanced", "Growth"}
    for title in ("yours", "Conservative", "Balanced", "Growth"):
        assert round(sum(r[title] for r in rows)) == 100
    assert next(r for r in rows if r["asset_class"] == "Bonds")["yours"] == 0


def test_the_mix_comparison_is_four_stacked_bars_in_the_asset_class_colours():
    from src.web_app.app import PORTFOLIO_COLORS, mix_chart

    rows = pf.profile_comparison(pf.analyze_portfolio(pf.load_sample("big_tech_concentrated")))
    fig = mix_chart(rows)
    assert fig.layout.barmode == "stack"
    assert [t.name for t in fig.data] == [r["asset_class"] for r in rows]
    for trace, row in zip(fig.data, rows, strict=True):
        assert list(trace.y) == ["This portfolio", "Conservative", "Balanced", "Growth"]
        assert list(trace.x) == [row["yours"], row["Conservative"], row["Balanced"], row["Growth"]]
    by_name = {t.name: t for t in fig.data}
    assert by_name["Bonds"].marker.color == PORTFOLIO_COLORS["bond"]      # as in the donut above it
    assert list(by_name["Cash"].text) == ["", "8%", "", ""]               # a sliver's label wouldn't fit


def test_refresh_prices_values_at_quotes_and_marks_what_kept_its_file_price(capsys):
    refreshed = pf.refresh_prices(PORTFOLIO)
    by = {h["ticker"]: h for h in refreshed["holdings"]}
    assert by["AAPL"]["price"] == 228.5 and by["AAPL"]["file_price"] == 200.0 and by["AAPL"]["value"] == 2285.0
    assert by["AAPL"]["price_source"] == "quote" and by["AAPL"]["quote_day"] == "2026-12-11"
    assert by["ZZZZ"]["price_source"] == "file" and by["ZZZZ"]["price"] == 100.0
    assert by["CASH"]["price_source"] == "file" and "priced_at" in refreshed
    assert pf.refresh_prices(refreshed)["holdings"][0]["file_price"] == 200.0   # the loaded price is kept
    logs = capsys.readouterr().err
    assert "ZZZZ" not in logs and "AAPL" not in logs and '"quoted": 2' in logs   # tickers stay out of the logs


def test_alpha_vantage_calls_left_only_counts_when_it_is_used(monkeypatch):
    assert market_api.alpha_vantage_calls_left() is None                    # mock mode
    monkeypatch.setenv("DATA_MODE", "live")
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "fake")
    from src.core.config import get_settings
    get_settings.cache_clear()
    market_api.reset_market_client()
    try:
        assert market_api.alpha_vantage_calls_left() == get_settings().alpha_vantage_per_day
    finally:
        get_settings.cache_clear()


def test_a_chat_question_about_swings_gets_the_risk_figures():
    out = PortfolioAgent()({"user_query": "How volatile is my portfolio?", "portfolio": pf.load_sample("balanced"),
                            "route": {"agents": ["portfolio"]}})
    result = out["agent_results"][0]
    assert "**Past ups and downs**" in result["content"] and "Volatility" in result["content"]
    assert result["data"]["risk"]["months"] >= 11 and "comparison" not in result["data"]["risk"]
    assert "S&P 500 fund (SPY)" in result["content"]
    plain = PortfolioAgent()({"user_query": "How diversified is it?", "portfolio": pf.load_sample("balanced"),
                              "route": {"agents": ["portfolio"]}})["agent_results"][0]
    assert "risk" not in plain["data"]


def _app() -> AppTest:
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src" / "web_app" / "app.py"), default_timeout=20)
    at.session_state["profile"] = copy.deepcopy(TEST_PROFILE)
    at.session_state["profile_saved"] = True
    at.run()
    next(s for s in at.selectbox if s.key == "portfolio_sample").set_value("big_tech_concentrated").run()
    assert not at.exception
    return at


def _holdings(at):
    return next(d.value for d in at.dataframe if "Value ($)" in d.value.columns)


def test_the_tab_refreshes_prices_and_measures_risk_on_a_click():
    at = _app()
    assert "Price from" not in _holdings(at).columns
    at.button(key="portfolio_refresh_prices").click().run()
    assert not at.exception and "priced_at" in at.session_state["loaded_portfolio"]
    table = _holdings(at)
    assert "Price from" in table.columns and set(table["Price from"]) <= {"Quote, 2026-12-11", "File price (no quote found)"}
    assert any("Prices refreshed" in c.value for c in at.caption)

    assert "portfolio_risk" not in at.session_state
    at.button(key="portfolio_measure_risk").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Volatility (a year)"].endswith("%") and metrics["Largest drop"].endswith("%")
    drop = next(m for m in at.metric if m.label == "Largest drop")
    assert drop.delta.startswith("S&P 500 fund: ") and any(m.label.startswith("Change, ") for m in at.metric)
    assert at.session_state["portfolio_risk"]["figures"]["comparison"]["days"]
    table = next(e for e in at.expander if e.label == "See the percentages")   # the sample-mix comparison
    assert not table.proto.expanded and "This portfolio" in table.dataframe[0].value.columns
