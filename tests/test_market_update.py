"""Recent news for one ticker, and the market update for a loaded portfolio. All offline."""
from __future__ import annotations

import copy

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from src.agents import market as market_mod
from src.agents import news as news_mod
from src.agents.market import HoldingsMarketAgent, holdings_facts
from src.agents.news import HoldingsNewsAgent, NewsAgent, ticker_query
from src.data import market_api, news_api
from src.data.market_api import HistoryUnavailable, MarketClient
from src.utils.calculators import holding_trend
from src.web_app import app as app_mod

PROFILE = {"name": "Sam", "knowledge_level": "beginner", "risk_tolerance": "balanced", "source": "profile",
           "goals": [{"name": "Emergency fund", "target": 10000.0, "years": 2.0}]}


def state(*tickers):
    return {"user_query": "news?", "route": {"tickers": list(tickers)}, "profile": PROFILE}


def run(agent, *tickers):
    return agent(state(*tickers))["agent_results"][0]


def fake_news(calls=None, provider="tavily", empty=()):
    def search(query, max_results=None, days=None):
        if calls is not None:
            calls.append((query, max_results, days))
        items = [] if any(t in query for t in empty) else [
            {"title": f"{query} {n}", "url": f"https://example.com/{n}", "source": "example.com", "published": "Fri, 18 Dec 2026",
             "snippet": "text"} for n in range(max_results or 2)]
        return {"query": query, "items": items, "fetched_at": "2026-12-19T12:00:00+00:00", "cache_status": "miss",
                "freshness": {"status": "live", "as_of": "2026-12-19", "provider": provider}}
    return search


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.messages = reply, None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content=self.reply, usage_metadata={"input_tokens": 9, "output_tokens": 3, "total_tokens": 12})


# --------------------------------------------------------------------------- news about one ticker


def test_ticker_news_searches_by_name_and_looks_back_further(monkeypatch):
    calls: list = []
    monkeypatch.setattr(news_api, "search_news", fake_news(calls))
    monkeypatch.setattr(market_api, "security_name", lambda t: "Visa Inc." if t == "V" else None)
    llm = FakeLLM("- Visa did a thing [1]")
    monkeypatch.setattr(news_mod, "get_llm", lambda **kw: llm)
    result = run(NewsAgent(), "V")
    assert calls == [("Visa Inc. (V) stock or fund news", None, 7)]
    assert "The question is about Visa Inc. (V)" in llm.messages[0].content
    assert len(result["citations"]) == 1                             # only the source the summary used
    assert news_mod.NO_TIPS in llm.messages[0].content
    assert ticker_query("ZZZZ") == "ZZZZ ticker symbol news"


def test_search_directory_pages_are_dropped():
    assert news_mod.without_tips({"items": [{"title": "Ecebs", "source": "tavily.com"}]})["items"] == []


@pytest.mark.parametrize("title, kept", [
    ("JPMorgan Chase & Co. (JPM) Stock Price, Chart & News", False),
    ("BND Crosses Above Its 50-Day Moving Average", False),
    ("JPM News Today | Why did JPMorgan Chase & Co. stock go up today?", False),
    ("3 Top-Ranked Balanced Mutual Funds Poised for Significant Returns", False),
    ("Should You Buy Vanguard Total International Stock ETF (VXUS) in December?", False),
    ("Underweight Position in Apple (AAPL) Detracts as Stock Rallies", False),
    ("Apple Inc. (AAPL) Stock Price, News, Quote & History - Yahoo Finance", False),
    ("Visa (V) Registers a Bigger Fall Than the Market", True),
    ("Visa to buy payments firm for $2 billion", True),
    ("Best Buy reports higher holiday sales", True),
])
def test_stock_tips_and_quote_pages_are_dropped(title, kept):
    result = {"items": [{"title": title, "source": "example.com"}]}
    assert bool(news_mod.without_tips(result)["items"]) is kept and len(result["items"]) == 1


def test_the_news_window_has_its_own_cache_entry():
    assert news_api.cache_key("AAPL news", 5, 7) != news_api.cache_key("AAPL news", 5) == "news:5:aapl news"


# --------------------------------------------------------------------------- every holding: prices and trends


def explain_trends(*tickers):
    rows, _ = app_mod._holding_trends(list(tickers))
    return HoldingsMarketAgent()({"holding_trends": rows, "profile": PROFILE})["agent_results"][0]


def test_trends_come_from_code_for_each_holding_and_name_what_is_missing():
    rows, missing = app_mod._holding_trends(["AAPL", "ZZZZ", "BND"])
    assert [r["ticker"] for r in rows] == ["AAPL", "BND"] and missing == ["ZZZZ"]
    assert rows[0]["price"] == 228.5 and set(rows[0]["changes"]) == {"1 month", "6 months", "1 year"}
    assert rows[1]["changes"]["6 months"] == 0 and rows[1]["largest_drop"] == 0
    assert holdings_facts(rows).startswith("Over the last 6 months, **1 of 2** rose. The strongest was **AAPL**")


def test_the_market_agent_only_explains_and_looks_nothing_up(monkeypatch):
    rows, _ = app_mod._holding_trends(["AAPL", "MSFT"])
    monkeypatch.setattr(market_api, "get_history", lambda *a, **k: pytest.fail("the agent looked up prices"))
    llm = FakeLLM("They moved.")
    monkeypatch.setattr(market_mod, "get_llm", lambda **kw: llm)
    result = HoldingsMarketAgent()({"holding_trends": rows, "profile": PROFILE})["agent_results"][0]
    assert result["content"] == "They moved." and result["usage"]["input_tokens"] == 9 and result["error"] is None
    assert "- AAPL: 1 month" in llm.messages[1].content and "$" not in llm.messages[1].content


def test_the_market_agent_cannot_add_figures(monkeypatch):
    monkeypatch.setattr(market_mod, "get_llm", lambda **kw: FakeLLM("AAPL could gain 77.7% next."))
    result = explain_trends("AAPL")
    assert "77.7" not in result["content"] and market_mod.HOLDINGS_NOTICE in result["content"]


def test_short_histories_are_unknown_not_zero():
    row = {"ticker": "NEW", **holding_trend(["2026-12-17", "2026-12-18"], [10.0, 11.0])}
    assert row["day"] == pytest.approx(10) and set(row["changes"].values()) == {None} and row["largest_drop"] is None
    assert "isn't six months of prices" in holdings_facts([row]) and holding_trend(["2026-12-18"], [11.0]) is None


def test_a_holding_lookup_skips_alpha_vantage_and_stays_out_of_the_logs(capsys):
    from src.core.config import get_settings
    import dataclasses

    live = dataclasses.replace(get_settings(), data_mode="live", alpha_vantage_api_key="fake")
    calls: list = []
    client = MarketClient(settings=live, http_get=lambda *a, **k: calls.append(1), yf_history=lambda s, t: None)
    assert client.get_history("AAPL", holding=True)["freshness"]["status"] == "fallback" and calls == []
    with pytest.raises(HistoryUnavailable):
        client.get_history("ZZZZ", holding=True)
    err = capsys.readouterr().err
    assert "(holding)" in err and "AAPL" not in err and "ZZZZ" not in err


# --------------------------------------------------------------------------- every holding: news


def test_holdings_news_numbers_sources_across_tickers(monkeypatch):
    calls: list = []
    monkeypatch.setattr(news_api, "search_news", fake_news(calls, empty=("BND",)))
    llm = FakeLLM("- **AAPL** rose [2] https://bad.example\n- **MSFT** grew [3][9]")
    monkeypatch.setattr(news_mod, "get_llm", lambda **kw: llm)
    result = run(HoldingsNewsAgent(), "AAPL", "BND", "MSFT")
    assert sorted(calls) == [(f"{t} ticker symbol news", 5, 7) for t in ("AAPL", "BND", "MSFT")]
    sent = llm.messages[1].content
    assert [c["title"] for c in result["citations"]] == ["AAPL ticker symbol news 1", "MSFT ticker symbol news 0"]
    assert "rose [1]" in result["content"] and "grew [2]" in result["content"] and "[9]" not in result["content"]
    assert news_mod.NO_TIPS in llm.messages[0].content and "(no results)" in sent and "[3] MSFT" in sent
    assert "bad.example" not in result["content"] and result["usage"]["output_tokens"] == 3


def test_holdings_news_without_an_llm_lists_the_results(monkeypatch):
    monkeypatch.setattr(news_api, "search_news", fake_news(empty=("BND",)))
    result = run(HoldingsNewsAgent(), "AAPL", "BND")
    assert "- **BND**: no news found this week" in result["content"] and news_mod.LLM_NOTICE in result["content"]
    assert "[2]" in result["content"]


def test_holdings_news_never_passes_educational_pages_off_as_news(monkeypatch):
    result = run(HoldingsNewsAgent(), "AAPL")                       # mock mode: only the sample pages
    assert result["content"] == news_mod.NO_LIVE_NEWS and result["citations"] == [] and result["error"]

    real = fake_news()

    def flaky(query, *a):
        if "MSFT" in query:
            raise news_api.NewsUnavailable("down")
        return real(query, *a)

    monkeypatch.setattr(news_api, "search_news", flaky)
    assert "didn't work for MSFT" in run(HoldingsNewsAgent(), "AAPL", "MSFT")["content"]


# --------------------------------------------------------------------------- the app


def test_update_tickers_are_the_largest_without_cash():
    def h(ticker, value, kind="stock", cls="us_equity"):
        return {"ticker": ticker, "value": value, "asset_type": kind, "asset_class": cls}

    holdings = [h("A", 1), h("B", 3), h("VMFXX", 9, "cash", "cash"), h("C", 2)]
    assert app_mod.update_tickers(holdings, 2) == (["B", "C"], ["A"])


def app():
    at = AppTest.from_file("../src/web_app/app.py", default_timeout=30)
    at.session_state["profile"], at.session_state["profile_saved"] = copy.deepcopy(PROFILE), True
    return at.run()


def shown(at, text):
    return any(text in m.value for m in at.markdown)


def load(at, stem):
    next(s for s in at.selectbox if s.key == "portfolio_sample").set_value(stem).run()


def test_market_update_runs_only_on_a_click_and_belongs_to_its_portfolio():
    at = app()
    load(at, "balanced")
    assert "portfolio_update" not in at.session_state and not shown(at, "Prices and trends")
    at.button(key="portfolio_market_update").click().run()
    assert not at.exception and shown(at, "Prices and trends") and shown(at, "Live news is unavailable")
    tickers = at.session_state["portfolio_update"]["tickers"]
    assert "VMFXX" not in tickers and "AAPL" in tickers
    assert any("Cash isn't included, because its price doesn't move: VMFXX." in c.value for c in at.caption)
    assert any("No prices found for" in c.value for c in at.caption)    # VXUS and others aren't in the test file
    update = at.session_state["portfolio_update"]
    update["news"]["citations"] = [{"title": "Headline", "source": "reuters.com", "category": None,
                                    "url": "https://example.com/a", "kind": "news"}]
    at.run()
    assert not at.exception and shown(at, "1. [Headline](https://example.com/a) — reuters.com")   # in the Sources box
    load(at, "growth")
    assert not at.exception and not shown(at, "Prices and trends")      # never shown beside other holdings


def test_market_update_names_the_cash_it_skips():
    at = app()
    load(at, "all_eggs_one_basket")                                     # TSLA, VOO and SPAXX (a money market fund)
    caption = next(c.value for c in at.caption if c.value.startswith("See how each holding"))
    assert "Cash isn't included, because its price doesn't move: SPAXX." in caption
    load(at, "sector_sampler")                                          # no cash: no sentence about it
    caption = next(c.value for c in at.caption if c.value.startswith("See how each holding"))
    assert "Cash isn't included" not in caption


def test_recent_news_button_works_without_a_lookup_and_never_mixes_tickers():
    at = app()
    at.button(key="markets_news_button").click().run()                   # AAPL, in mock mode
    assert not at.exception and shown(at, "Recent news: AAPL") and shown(at, "Live news is unavailable right now")
    look_up = next(b for b in at.button if b.label == "Look up")
    look_up.click().run()
    assert shown(at, 'aria-level="3">AAPL<') and shown(at, "Recent news: AAPL")   # the same ticker: both stay
    next(t for t in at.text_input if t.key == "markets_ticker_input").set_value("MSFT")
    next(b for b in at.button if b.label == "Look up").click().run()
    assert shown(at, 'aria-level="3">MSFT<') and not shown(at, "Recent news:")
    next(t for t in at.text_input if t.key == "markets_ticker_input").set_value("NOT A TICKER!")
    at.button(key="markets_news_button").click().run()
    assert not at.exception and any("isn't a valid ticker symbol" in e.value for e in at.error)
