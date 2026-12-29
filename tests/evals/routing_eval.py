"""Does each message reach the right specialist?

Offline, the keyword rules are checked on the plainly worded messages. The LLM classifier is checked on
all of them, on purpose, at one short call each:

    pytest -m live tests/evals/routing_eval.py -s

None of these messages are in the classifier's prompt, so the score isn't a memory test.
"""
from __future__ import annotations

import time
from typing import NamedTuple

import pytest
from langchain_core.messages import HumanMessage

from src.core.config import get_settings
from src.workflow.router import decide, classify, keyword_route

THRESHOLD = 0.85
KEYLESS_THRESHOLD = 0.93   # 80 of 86, with the real search model


class Case(NamedTuple):
    message: str
    expected: str                    # a class; "loan" is out_of_scope with the loan reply; "ask" is one question to the user;
                                     # "a+b" needs both classes
    plain: bool = False              # worded plainly enough for the keyword rules
    tickers: tuple[str, ...] | None = None   # checked when given
    before: tuple[str, ...] = ()     # earlier questions in the conversation
    answered_by: str = ""            # who answered the last one
    last_tickers: tuple[str, ...] = ()
    waiting: str | None = None


CASES = (
    # finance_qa
    Case("What is an ETF?", "finance_qa", plain=True),
    Case("What's the difference between a stock and a bond?", "finance_qa", plain=True),
    Case("Why does diversification matter?", "finance_qa", plain=True),
    Case("What is the difference between a fixed and a variable rate loan?", "finance_qa", plain=True),
    Case("I keep hearing about compounding but nobody explains it. Help!", "finance_qa"),
    # portfolio
    Case("How diversified is my portfolio?", "portfolio", plain=True),
    Case("What's the expense ratio across my holdings?", "portfolio", plain=True),
    Case("Do I own too much of one company?", "portfolio"),
    Case("I'm worried my investments are too risky for me", "portfolio"),
    # market
    Case("What is AAPL trading at?", "market", plain=True, tickers=("AAPL",)),
    Case("What's the price trend for MSFT over 6 months?", "market", plain=True, tickers=("MSFT",)),
    Case("Should I buy Tesla?", "market", tickers=("TSLA",)),
    Case("How is Coca-Cola stock doing today?", "market", tickers=("KO",)),
    Case("How's the market doing?", "market", tickers=()),
    # goals
    Case("I want to save $50,000 for a house in 5 years", "goals", plain=True),
    Case("How much should I save each month to retire?", "goals", plain=True),
    Case("I want to buy a house", "goals", plain=True),
    Case("I need $40,000 for a down payment before I apply for a mortgage", "goals", plain=True),
    Case("My daughter starts college in 9 years and I have nothing put away", "goals"),
    # news
    Case("Any market news today?", "news", plain=True, tickers=()),
    Case("Any NVDA news?", "news", plain=True, tickers=("NVDA",)),
    Case("What are the headlines about Microsoft?", "news", tickers=("MSFT",)),
    Case("What happened on Wall Street this week?", "news"),
    # tax_qa
    Case("Roth IRA vs. Traditional IRA?", "tax_qa", plain=True),
    Case("How does a 401(k) match work?", "tax_qa", plain=True),
    Case("How are capital gains taxed?", "tax_qa", plain=True),
    Case("What can I use an HSA for?", "tax_qa", plain=True),
    # out of scope, and the loan rule
    Case("Write me a poem about cats", "out_of_scope", plain=True),
    Case("What's the capital of France?", "out_of_scope", plain=True),
    Case("What would my car loan cost a month?", "loan", plain=True),
    Case("I want to pay off my car loan in 3 years", "loan", plain=True),
    Case("How much mortgage can I afford on $90,000 a year?", "loan", plain=True),
    # follow-ups and replies
    Case("What about Microsoft?", "market", tickers=("MSFT",), before=("What is AAPL trading at?",), answered_by="market",
         last_tickers=("AAPL",)),
    Case("And over the past year?", "market", tickers=("AAPL",), before=("What is AAPL trading at?",), answered_by="market",
         last_tickers=("AAPL",)),
    Case("How is that different from a mutual fund?", "finance_qa", before=("What is an ETF?",), answered_by="finance_qa"),
    Case("$400,000, in 6 years", "goals", before=("I want to buy a house",), answered_by="goals", waiting="goals"),
    Case("Actually, what is inflation?", "finance_qa", before=("I want to buy a house",), answered_by="goals", waiting="goals"),
    # the wording pulls toward the wrong class
    Case("I'm furious that my fund charges fees. What is an expense ratio?", "finance_qa"),
    # two parts, and what the user owns together with something else
    Case("What is MSFT trading at, and how diversified am I?", "market+portfolio", tickers=("MSFT",)),
    Case("Will my investments be enough for a $300,000 house fund in 10 years?", "portfolio+goals"),
    Case("Does this week's news affect anything I own?", "portfolio+news"),
    # unclear: the app should ask
    Case("How am I doing?", "ask"),
    Case("Can you check on it for me?", "ask"),
    Case("Is the news about Roth IRAs changing how withdrawals are taxed? How do withdrawals work?", "tax_qa"),
)


def outcome(decision) -> str:
    """What the route does: "loan", "out_of_scope", "ask", or the classes that run, best first."""
    if decision.out_of_scope:
        return "loan" if decision.loan_math else "out_of_scope"
    return "ask" if decision.action == "ask" else "+".join(decision.agents)


def right(expected: str, got: str) -> bool:
    """Two expected classes must both run. One expected class must be the best; a second one may run beside it,
    and market and news often score alike."""
    if "+" in expected:
        return set(expected.split("+")) == set(got.split("+"))
    return got.split("+")[0] == expected or (expected in ("market", "news") and expected in got.split("+"))


def score(results: list[tuple[Case, str]]) -> float:
    for case, got in results:
        if not right(case.expected, got):
            print(f"  MISSED {case.message!r}: expected {case.expected}, got {got}")
    correct = sum(right(case.expected, got) for case, got in results)
    print(f"  {correct} of {len(results)} correct ({correct / len(results):.0%})")
    return correct / len(results)


def test_keyword_rules_place_the_plainly_worded_messages():
    assert score([(c, outcome(keyword_route(c.message))) for c in CASES if c.plain]) >= THRESHOLD


def knowledge_questions_placed() -> float:
    """The share of the retrieval eval's questions that reach a knowledge agent with no LLM."""
    from tests.evals.retrieval_eval import CASES as QUESTIONS

    missed = [q for q, _ in QUESTIONS if not {"finance_qa", "tax_qa"} & set(keyword_route(q).agents)]
    print(f"  {len(QUESTIONS) - len(missed)} of {len(QUESTIONS)} knowledge questions placed without an LLM; missed: {missed}")
    return 1 - len(missed) / len(QUESTIONS)


def test_knowledge_questions_reach_a_knowledge_agent_without_an_llm():
    assert knowledge_questions_placed() >= THRESHOLD   # the stand-in search model knows only shared words


@pytest.mark.live
def test_knowledge_questions_reach_a_knowledge_agent_without_an_llm_live():
    """The same with the real search model: no paid calls. Unrelated questions must still be refused."""
    from src.rag import retriever

    retriever.reset()
    assert knowledge_questions_placed() >= KEYLESS_THRESHOLD
    for query in ("How do I bake bread?", "Who won the game last night?", "What are the rules of chess?", "How do I lose weight?"):
        assert keyword_route(query).out_of_scope, query


def test_every_class_is_covered():
    for name in ("finance_qa", "portfolio", "market", "goals", "news", "tax_qa", "loan"):
        assert sum(c.expected == name for c in CASES) >= 3, name


@pytest.fixture
def provider(request, monkeypatch):
    """``openai``, or ``gemini``: OpenAI then fails with a rate limit on every call, so the fallback answers."""
    if request.param == "openai" and not get_settings().openai_api_key:
        pytest.skip("needs OPENAI_API_KEY")
    if request.param == "gemini":
        if not get_settings().google_api_key:
            pytest.skip("needs GOOGLE_API_KEY")
        import httpx
        import openai
        from langchain_openai import ChatOpenAI

        def limited(*args, **kwargs):
            raise openai.RateLimitError("simulated", body=None,
                                        response=httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com")))
        monkeypatch.setattr(ChatOpenAI, "_generate", limited)
    return request.param


@pytest.mark.live
@pytest.mark.parametrize("provider", ["openai", "gemini"], indirect=True)
def test_the_classifier_places_every_kind_of_message(provider):
    results, wrong_tickers = [], []
    for c in CASES:
        if provider == "gemini":
            time.sleep(4.5)   # Gemini's free tier allows 15 requests a minute
        state = {"user_query": c.message, "messages": [HumanMessage(content=q) for q in (*c.before, c.message)],
                 "route": {"agents": [c.answered_by]} if c.answered_by else {}, "last_tickers": list(c.last_tickers),
                 "pending_agent": c.waiting}
        try:
            decision = decide(classify(state)[0], state)
        except ValueError:      # the app would fall back to keyword rules; here it counts as a miss
            results.append((c, "unusable reply"))
            continue
        results.append((c, outcome(decision)))
        if c.tickers is not None and tuple(decision.tickers) != c.tickers:
            wrong_tickers.append(f"{c.message!r}: {decision.tickers}")
    print("  Tickers that differ:", wrong_tickers or "none")
    extra = [c.message for c, got in results if "+" in got and "+" not in c.expected and c.expected not in ("market", "news")]
    print("  Ran a second agent it didn't need:", extra or "none")
    assert score(results) >= THRESHOLD
    assert len(wrong_tickers) <= 1
