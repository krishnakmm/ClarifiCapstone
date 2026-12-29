"""The Portfolio tab's explanation: code works out every figure, the agent only explains them. Offline."""
from __future__ import annotations

import copy

import openai
import httpx
import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from src.agents import portfolio as pf
from src.core.base_agent import LLMUnavailable, has_only_known_numbers

PROFILE = {"name": "Priyanka", "knowledge_level": "beginner", "risk_tolerance": "balanced", "source": "profile",
           "goals": [{"name": "Emergency fund", "target": 10000.0, "years": 2.0}]}


class FakeLLM:
    def __init__(self, reply="", error=None):
        self.reply, self.error, self.messages, self.calls = reply, error, None, 0

    def invoke(self, messages):
        self.messages, self.calls = messages, self.calls + 1
        if self.error:
            raise self.error
        return AIMessage(content=self.reply, usage_metadata={"input_tokens": 9, "output_tokens": 3, "total_tokens": 12})


def metrics_of(stem):
    return pf.analyze_portfolio(pf.load_sample(stem))


@pytest.mark.parametrize("text, ok", [
    ("About 57% is technology.", True),
    ("It scores 41 out of 100.", True),
    ("Three funds, or 3 of them.", True),
    ("Fees are 0.1%.", True),             # rounded
    ("About 58% is technology.", False),
    ("It could grow 7% a year.", False),
    ("That's $5 a month.", False),
    ("In 25 years", False),
])
def test_only_known_numbers_are_accepted(text, ok):
    assert has_only_known_numbers(text, "Technology 57%, score 41 out of 100, fees 0.08%") is ok


def test_the_llm_gets_shares_and_judgments_but_no_amounts():
    facts = pf.portfolio_facts(metrics_of("big_tech_concentrated"))
    assert "Diversification score: 41 out of 100 (middling)" in facts and "Technology 57%" in facts
    assert "$" not in facts and "81,575" not in facts and "Big Tech" not in facts


def test_code_writes_what_to_watch():
    text = pf.watch_points(metrics_of("big_tech_concentrated"), "balanced")
    assert "Technology is 57% of your stock holdings" in text and "holds more in stocks than ClariFi links with balanced" in text
    assert "holds less in stocks" in pf.watch_points(metrics_of("bond_bunker"), "balanced")
    assert "doesn't say whether the portfolio is right for you" in pf.watch_points(metrics_of("growth"), "growth")
    assert "Nothing here crosses a level" in pf.watch_points(metrics_of("bond_bunker"), None)


def test_the_agent_gets_finished_figures_and_logs_no_holdings(monkeypatch, capsys):
    llm = FakeLLM("**The big picture:** mostly stocks, 57% technology.")
    monkeypatch.setattr(pf, "get_llm", lambda **kw: llm)
    metrics = pf.analyze_portfolio(pf.load_sample("big_tech_concentrated"))
    result = pf.PortfolioAnalyst()({"portfolio_metrics": metrics, "profile": PROFILE})["agent_results"][0]
    assert result["content"].startswith(llm.reply + "\n\n**What to watch:**") and result["disclaimer"] and result["data"]["explanation"] == "llm"
    assert "$" not in llm.messages[1].content
    logs = capsys.readouterr().err
    assert '"portfolio_explained"' in logs and metrics["largest"]["ticker"] not in logs and "Priyanka" not in logs


@pytest.mark.parametrize("llm, error", [
    (FakeLLM(error=LLMUnavailable("no key")), "llm_unavailable"),
    (FakeLLM(error=openai.APITimeoutError(request=httpx.Request("POST", "https://x"))), "llm_unavailable"),
    (FakeLLM("  "), "llm_bad_output"),
    (FakeLLM("It will return 23.4% a year."), "llm_ungrounded_figure"),
])
def test_an_unusable_explanation_is_not_shown(monkeypatch, capsys, llm, error):
    monkeypatch.setattr(pf, "get_llm", lambda **kw: llm)
    metrics = pf.analyze_portfolio(pf.load_sample("balanced"))
    result = pf.PortfolioAnalyst()({"portfolio_metrics": metrics, "profile": PROFILE})["agent_results"][0]
    assert result["content"] == pf.NO_EXPLANATION and result["data"]["explanation"] == "none"
    assert f'"error": "{error}"' in capsys.readouterr().err


def test_the_tab_explains_only_on_a_click_and_never_beside_another_portfolio(monkeypatch):
    llm = FakeLLM("**The big picture:** it is a mix.")
    monkeypatch.setattr(pf, "get_llm", lambda **kw: llm)
    at = AppTest.from_file("../src/web_app/app.py", default_timeout=30)
    at.session_state["profile"], at.session_state["profile_saved"] = copy.deepcopy(PROFILE), True
    at.run()

    def load(stem):
        next(s for s in at.selectbox if s.key == "portfolio_sample").set_value(stem).run()

    def shown():
        return any("it is a mix" in m.value for m in at.markdown)

    load("balanced")
    assert llm.calls == 0 and not shown()
    assert any(m.label == "Diversification score" for m in at.metric)      # figures need no agent
    at.button(key="portfolio_explain").click().run()
    assert not at.exception and llm.calls == 1 and shown() and at.button(key="portfolio_explain").disabled
    load("growth")
    assert llm.calls == 1 and not shown() and not at.button(key="portfolio_explain").disabled
