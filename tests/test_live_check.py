"""A small check against the real LLM, quote and news services, run on purpose before a PR:

    pytest -m live tests/test_live_check.py

It costs about 22 short LLM calls, 3 news searches and a few quotes. It checks that answers really came from
the live services and carry the disclaimer, not their exact wording.
"""
from __future__ import annotations

import uuid

import pytest

from src.core.config import get_settings
from src.web_app.profile_tab import SAMPLE_PROFILE
from src.workflow.workflow import build_graph, run_turn

pytestmark = pytest.mark.live


@pytest.fixture(scope="module", autouse=True)
def live_mode():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RUN_MODE", "live")
        patch.setenv("DATA_MODE", "live")
        get_settings.cache_clear()
        if not get_settings().openai_api_key or not get_settings().tavily_api_key:
            pytest.skip("needs OPENAI_API_KEY and TAVILY_API_KEY")
        yield
    get_settings.cache_clear()


@pytest.fixture(scope="module")
def graph():
    return build_graph()


def ask(graph, question, thread=None, portfolio=None):
    turn = run_turn(graph, question, thread or uuid.uuid4().hex, portfolio=portfolio, profile=SAMPLE_PROFILE)
    assert turn["disclaimer"] and turn["results"], turn["answer"]
    result = turn["results"][0]
    assert not result.get("error"), result
    return result


@pytest.mark.parametrize("question", ["What is AAPL trading at?", "Should I buy TSLA?"])   # tickers, so keyword routing would work too
def test_market_answers_use_live_prices_and_the_llm(graph, question):
    result = ask(graph, question)
    assert result["agent"] == "market" and result["freshness"]["status"] in ("live", "cached")
    assert result["usage"]["output_tokens"] > 0


@pytest.mark.parametrize("question", ["Any market news today?", "What are the latest headlines about interest rates?"])
def test_news_answers_use_a_live_search_and_the_llm(graph, question):
    result = ask(graph, question)
    assert result["agent"] == "news" and result["freshness"]["provider"] == "tavily"
    assert result["usage"]["output_tokens"] > 0 or not result["data"]["items"]


def test_a_goal_in_one_message_is_read_by_the_llm(graph):
    result = ask(graph, "I want $50,000 in 5 years")
    assert result["agent"] == "goals" and result["usage"]["output_tokens"] > 0


def test_a_goal_over_two_messages_keeps_its_place(graph):
    thread = uuid.uuid4().hex
    assert ask(graph, "I want to buy a house", thread)["agent"] == "goals"
    assert ask(graph, "$400,000, in 6 years", thread)["agent"] == "goals"


def test_the_portfolio_explanation_comes_from_the_llm():
    from src.agents import portfolio as pf

    sample = pf.load_sample("balanced")
    state = {"portfolio_metrics": pf.analyze_portfolio(sample), "profile": SAMPLE_PROFILE}
    result = pf.PortfolioAnalyst()(state)["agent_results"][0]
    assert result["data"]["explanation"] == "llm"


def test_news_for_holdings_comes_from_a_live_search():
    from src.agents.news import HoldingsNewsAgent

    result = HoldingsNewsAgent()({"route": {"agents": ["news"], "tickers": ["AAPL"]}, "profile": SAMPLE_PROFILE})["agent_results"][0]
    assert not result.get("error") and "saved headlines" not in result["content"]
