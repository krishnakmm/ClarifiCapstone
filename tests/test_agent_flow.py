"""The whole agreed flow, from the input guard to the Answer Synthesizer, with fake LLMs: no network.
Finance Q&A and Tax Education are still mocks, so the flow is tested around them."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from src.agents import finance_qa as fqa
from src.agents import portfolio as pf
from src.core import logger
from src.core.base_agent import NAME_TOKEN, LLMUnavailable, education_rules, get_llm
from src.core.config import get_settings
from src.web_app.profile_tab import SAMPLE_PROFILE
from src.workflow import guards, synthesizer
from src.workflow import router as router_mod
from src.workflow import workflow as workflow_mod
from src.workflow.router import CHOICES, Classification, picked_choice
from src.workflow.synthesizer import ADVICE_NOTE, Verdict, clean, merge
from src.workflow.workflow import (
    KEPT_LOCAL_ANSWER,
    PERMISSION_QUESTION,
    build_graph,
    resume_turn,
    run_button,
    run_turn,
)

PROFILE = {**SAMPLE_PROFILE, "name": "Will", "goals": []}


def scores(*pairs, tickers=()):
    return Classification(scores=[{"name": n, "confidence": c, "question": q[0] if q else ""} for n, c, *q in pairs],
                          tickers=list(tickers), category=None, asks_for_loan_math=False, reason="Because.")


class FakeLLM:
    """Gives out structured replies in order and keeps every prompt."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def with_structured_output(self, schema, include_raw=False):
        return self

    def invoke(self, messages):
        self.prompts.append("\n".join(m.content for m in messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"raw": AIMessage(content="", usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}),
                "parsed": reply, "parsing_error": None}


@pytest.fixture
def classifier(monkeypatch):
    def use(*replies):
        llm = FakeLLM(*replies)
        monkeypatch.setattr(router_mod, "get_llm", lambda temperature=None, **kw: llm)
        return llm
    return use


@pytest.fixture
def judge(monkeypatch):
    def use(*replies):
        llm = FakeLLM(*replies)
        monkeypatch.setattr(synthesizer, "get_llm", lambda temperature=None, timeout=None: llm)
        return llm
    return use


def verdict(complete=True, missing="", agent="market", link="", parts=()):
    return Verdict(parts=[{"part": p, "answered_by": q} for p, q in parts], complete=complete, missing=missing, agent=agent,
                   link=link)


def own_portfolio(source="upload"):
    return {**pf.load_sample("balanced"), "name": "Our money", "source": source}


def state_of(graph, thread="t"):
    return graph.get_state({"configurable": {"thread_id": thread}}).values


# --------------------------------------------------------------------------- input guard: private details


@pytest.mark.parametrize(("text", "kept"), [
    ("My SSN is 123-45-6789. Can I open a Roth IRA?", "My SSN is [removed]. Can I open a Roth IRA?"),
    ("card 4111 1111 1111 1111 please", "card [removed] please"),
    ("My account number is 0012345678, what is an ETF?", "My account number is [removed], what is an ETF?"),
    ("routing #: 021000021", "routing #: [removed]"),
])
def test_private_numbers_are_removed(text, kept):
    assert guards.redact_private(text) == (kept, True)


@pytest.mark.parametrize("text", [
    "I want to save $1,000,000 by 2045", "My account has 500000 dollars", "Call me in 2026-2027", "AAPL at 228.50",
    "My target is 40000 in 6 years", "1234 5678 9012 3456",   # fails the check every card number passes
])
def test_ordinary_figures_are_kept(text):
    assert guards.redact_private(text) == (text, False)


def test_a_private_number_reaches_no_prompt_state_or_log_and_the_user_is_told(classifier):
    llm = classifier(scores(("tax_qa", 0.95)))
    graph = build_graph()
    turn = run_turn(graph, "My SSN is 123-45-6789. Can I open a Roth IRA?", "t")
    assert turn["answer"].startswith("_I removed a private number") and "123-45" not in turn["question"]
    everything = "".join(llm.prompts) + str(state_of(graph)) + logger.FILE_OVERRIDE.read_text(encoding="utf-8")
    assert "123-45-6789" not in everything


def test_the_name_is_hidden_from_prompts_and_state_and_put_back_in_the_answer(classifier):
    llm = classifier(scores(("goals", 0.95)))
    graph = build_graph()
    turn = run_turn(graph, "Hi, I'm Will. I want $50,000 in 5 years", "t", profile=PROFILE)
    assert "numbers work out, Will." in turn["answer"] and "Will." in turn["results"][0]["content"]
    assert turn["question"].startswith("Hi, I'm Will.")
    assert f"I'm {NAME_TOKEN}" in llm.prompts[0] and "Will" not in llm.prompts[0]
    assert "Will" not in str(state_of(graph)) and state_of(graph)["profile"]["name"] == NAME_TOKEN


def test_only_an_introduction_hides_the_name():
    assert guards.hide_name("Will AAPL go up? I'm Will", "Will") == f"Will AAPL go up? I'm {NAME_TOKEN}"
    assert guards.hide_name("What is an ETF?", "") == "What is an ETF?"


@pytest.mark.parametrize("damaged", ["{{name}}", "{name}", "{{ Name }}", "{{{name}}}"])
def test_a_damaged_token_is_still_replaced(damaged):
    assert guards.restore_name(f"Hi, {damaged}.", "Sam") == "Hi, Sam."
    assert guards.restore_name(f"Hi, {damaged}.", "") == "Hi."


def test_the_llm_is_told_how_to_use_the_token():
    assert NAME_TOKEN in education_rules({"name": NAME_TOKEN}) and "hidden" in education_rules({"name": NAME_TOKEN})


def test_too_many_messages_in_a_minute_stop_before_the_graph(monkeypatch):
    graph = build_graph()
    for n in range(get_settings().max_messages_per_minute):
        assert not guards.too_many("t", now=100.0 + n / 10)
    assert guards.too_many("t", now=110.0) and not guards.too_many("other", now=110.0)
    assert not guards.too_many("t", now=160.5)   # the first one is over a minute old
    monkeypatch.setattr(workflow_mod, "too_many", lambda thread: True)
    assert run_turn(graph, "What is an ETF?", "t")["answer"] == guards.TOO_MANY_ANSWER
    pressed = run_button(graph, "recent_news", "t", query="News?", tickers=["AAPL"])
    assert pressed["results"][0]["content"] == guards.TOO_MANY_ANSWER and not state_of(graph)


# --------------------------------------------------------------------------- asking when it isn't clear


def test_an_unclear_message_gets_one_question_and_runs_no_agent(classifier):
    classifier(scores(("portfolio", 0.4), ("goals", 0.35)))
    graph = build_graph()
    turn = run_turn(graph, "Is it going well?", "t")
    assert turn["agents"] == [] and "**my portfolio** or **my savings goal**" in turn["answer"] and turn["disclaimer"]
    assert turn["choices"] == ["My portfolio", "My savings goal"]
    assert state_of(graph)["pending_question"]["question"] == "Is it going well?"


def test_two_clear_classes_are_both_answered_without_a_question(classifier):
    # The live check showed the LLM calls every two-part question "either one", so only the scores decide.
    classifier(scores(("market", 0.94), ("portfolio", 0.92), tickers=["MSFT"]))
    turn = run_turn(build_graph(), "What is MSFT trading at, and how diversified am I?", "t", portfolio=pf.load_sample("balanced"))
    assert turn["agents"] == ["market", "portfolio"] and not turn["choices"]


def test_a_partly_clear_question_answers_the_clear_part_and_asks_about_the_other(classifier, judge):
    llm = classifier(scores(("market", 0.95, "What is AAPL trading at?"), ("portfolio", 0.4, "Is it going well?"),
                            ("goals", 0.38, "Is it going well?"), tickers=["AAPL"]))
    judged = judge(verdict(), verdict())
    graph = build_graph()
    turn = run_turn(graph, "What is AAPL at, and is it going well?", "t", portfolio=pf.load_sample("balanced"))
    assert turn["agents"] == ["market"] and turn["answer"].startswith("**AAPL**")
    assert "You also asked: _\u201cIs it going well?\u201d_." in turn["answer"]
    assert turn["choices"] == ["My portfolio", "My savings goal"]
    assert "<question>\nWhat is AAPL trading at?\n</question>" in judged.prompts[0]   # only the clear part is judged
    assert state_of(graph)["pending_question"] == {"question": "Is it going well?", "choices": ["portfolio", "goals"],
                                                   "tickers": []}
    reply = run_turn(graph, "My portfolio", "t")   # a button: no classifier call
    assert reply["agents"] == ["portfolio"] and len(llm.prompts) == 1 and not reply["choices"]


def test_picking_a_choice_answers_the_first_question_without_the_classifier(classifier):
    llm = classifier(scores(("portfolio", 0.4), ("goals", 0.35)))
    graph = build_graph()
    run_turn(graph, "Is it going well?", "t", portfolio=pf.load_sample("balanced"))
    turn = run_turn(graph, "My portfolio", "t")
    assert turn["agents"] == ["portfolio"] and "Balanced" in turn["answer"] and len(llm.prompts) == 1
    assert turn["trace"]["router"] == "reply" and state_of(graph)["pending_question"] is None


def test_a_reply_that_settles_nothing_gets_a_best_guess_and_never_a_second_question(classifier):
    llm = classifier(scores(("portfolio", 0.4), ("goals", 0.3)), scores(("portfolio", 0.4), ("goals", 0.3)))
    graph = build_graph()
    run_turn(graph, "Is it going well?", "t")
    turn = run_turn(graph, "you know, the thing", "t")
    assert "ClariFi just asked whether" in llm.prompts[1]
    assert turn["agents"] == ["portfolio"] and "best guess: my portfolio" in turn["answer"]
    assert turn["choices"] == ["My savings goal"]
    assert run_turn(graph, "My savings goal", "t")["agents"] == ["goals"]


def test_a_clear_new_question_replaces_the_open_one(classifier):
    classifier(scores(("portfolio", 0.4), ("goals", 0.3)), scores(("market", 0.95), tickers=["AAPL"]))
    graph = build_graph()
    run_turn(graph, "Is it going well?", "t")
    turn = run_turn(graph, "Never mind, what is Apple trading at?", "t")
    assert turn["agents"] == ["market"] and not turn["choices"] and state_of(graph)["pending_question"] is None


def test_an_unclear_reply_to_a_waiting_agent_goes_to_that_agent(classifier):
    classifier(scores(("goals", 0.95)), scores(("goals", 0.3), ("market", 0.2)))
    graph = build_graph()
    run_turn(graph, "Help me plan a savings goal", "t")
    turn = run_turn(graph, "umm not sure", "t")
    assert turn["agents"] == ["goals"] and not turn["choices"] and "best guess" not in turn["answer"]


def test_replies_pick_a_choice_only_when_they_are_clear():
    both = ["portfolio", "goals"]
    assert picked_choice("the portfolio one", both) == "portfolio" and picked_choice(CHOICES["goals"][0], both) == "goals"
    assert picked_choice("my portfolio and my goal", both) is None and picked_choice("no idea", both) is None
    assert picked_choice("I would like to ask you about my portfolio today", both) is None


# --------------------------------------------------------------------------- two specialists and hand-offs


def test_two_clear_parts_run_two_specialists_under_headings(classifier, judge):
    classifier(scores(("market", 0.95, "How is AAPL doing?"), ("portfolio", 0.9, "How much AAPL do I own?"), tickers=["AAPL"]))
    prompt = judge(verdict(link="Apple's price move affects the part of your portfolio held in it.")).prompts
    turn = run_turn(build_graph(), "How is Apple doing, and how much of it do I own?", "t", portfolio=pf.load_sample("balanced"))
    assert turn["agents"] == ["market", "portfolio"]
    assert turn["answer"].startswith("Apple's price move") and turn["answer"].index("#### Prices") < turn["answer"].index("#### Your portfolio")
    assert turn["trace"]["evaluation"] == "complete" and turn["trace"]["input_tokens"] == 200   # classifier and judge
    total = f"{sum(h['value'] for h in pf.load_sample('balanced')['holdings']):,.2f}"
    assert total in turn["answer"] and total not in prompt[0] and "[amount]" in prompt[0]   # amounts stay here


def test_a_portfolio_counts_toward_a_goal_only_when_asked(classifier):
    classifier(scores(("portfolio", 0.9), ("goals", 0.95)), scores(("portfolio", 0.9), ("goals", 0.95)))
    portfolio = pf.load_sample("balanced")
    total = sum(h["value"] for h in portfolio["holdings"])
    turn = run_turn(build_graph(), "Is my portfolio on track for my $200,000 retirement goal in 20 years?", "t", portfolio=portfolio)
    assert turn["agents"] == ["portfolio", "goals"] and "Counting your loaded portfolio" in turn["answer"]
    assert turn["results"][1]["data"]["current_savings"] == pytest.approx(total)
    turn = run_turn(build_graph(), "How risky is my portfolio? Also help me save $200,000 in 20 years", "t2", portfolio=portfolio)
    assert {r["agent"]: r for r in turn["results"]}["goals"]["data"]["current_savings"] == 0


def test_a_hand_off_without_a_portfolio_still_answers_the_second_part(classifier):
    classifier(scores(("portfolio", 0.9), ("goals", 0.95)))
    turn = run_turn(build_graph(), "Is my portfolio on track for $200,000 in 20 years?", "t")
    assert turn["agents"] == ["portfolio", "goals"] and "$200,000" in turn["results"][1]["content"]


def test_news_for_holdings_searches_their_tickers(classifier, monkeypatch):
    classifier(scores(("portfolio", 0.9), ("news", 0.95)))
    seen = {}
    monkeypatch.setattr(workflow_mod.HoldingsNewsAgent, "handle",
                        lambda self, state: seen.update(t=state["route"]["tickers"]) or {"content": "news"})
    run_turn(build_graph(), "What does today's news mean for my holdings?", "t", portfolio=pf.load_sample("balanced"))
    assert 1 <= len(seen["t"]) <= workflow_mod.HANDOFF_TICKERS and all(t.isalpha() for t in seen["t"])


def test_one_failing_specialist_leaves_the_other_answer(classifier, monkeypatch):
    classifier(scores(("market", 0.95), ("portfolio", 0.9), tickers=["AAPL"]))
    monkeypatch.setattr(workflow_mod.MarketAgent, "handle", lambda self, state: 1 / 0)
    turn = run_turn(build_graph(), "How is Apple doing and how diversified am I?", "t", portfolio=pf.load_sample("balanced"))
    assert "Something went wrong" in turn["answer"] and "Balanced" in turn["answer"] and turn["trace"]["errors"] == ["agent_error"]


def test_a_knowledge_base_and_a_market_answer_together_are_judged(classifier, judge):
    # Finance Q&A answers from the knowledge base, so its answer is checked like any other.
    classifier(scores(("finance_qa", 0.95), ("market", 0.9), tickers=["AAPL"]))
    llm = judge(verdict())
    turn = run_turn(build_graph(), "What is a stock, and what is AAPL trading at?", "t")
    assert turn["agents"] == ["finance_qa", "market"] and len(llm.prompts) == 1
    assert turn["trace"]["evaluation"] == "complete" and any(c["kind"] == "kb" for c in turn["citations"])


def test_three_clear_parts_run_three_specialists_together(classifier, judge):
    classifier(scores(("market", 0.95, "How is AAPL doing?"), ("news", 0.92, "Any news on AAPL?"),
                      ("portfolio", 0.9, "How much AAPL do I own?"), tickers=["AAPL"]))
    llm = judge(verdict(link="Apple's price and its news both bear on the part of your portfolio held in it."))
    turn = run_turn(build_graph(), "How is Apple doing, any news on it, and how much of it do I own?", "t",
                    portfolio=pf.load_sample("balanced"))
    assert turn["agents"] == ["market", "news", "portfolio"] and len(turn["results"]) == 3
    answer = turn["answer"]
    assert answer.startswith("Apple's price") and answer.index("#### Prices") < answer.index("#### Your portfolio")
    assert len(llm.prompts) == 1                                     # the synthesizer ran once, after all three


def test_no_more_than_max_agents_run_the_most_likely_first(classifier):
    classifier(scores(("finance_qa", 0.7), ("market", 0.95), ("news", 0.9), ("portfolio", 0.85), tickers=["AAPL"]))
    turn = run_turn(build_graph(), "What's a stock, how is AAPL, any news, and how much do I own?", "t",
                    portfolio=pf.load_sample("balanced"))
    assert get_settings().max_agents == 3 and turn["agents"] == ["market", "news", "portfolio"]


def test_a_hand_off_keeps_working_with_a_third_agent_alongside(classifier, judge):
    classifier(scores(("portfolio", 0.9), ("goals", 0.95), ("market", 0.9), tickers=["AAPL"]))
    llm = judge(verdict())
    portfolio = pf.load_sample("balanced")
    total = sum(h["value"] for h in portfolio["holdings"])
    turn = run_turn(build_graph(), "Is my portfolio on track for $200,000 in 20 years, and how is AAPL doing?", "t",
                    portfolio=portfolio)
    assert turn["agents"] == ["portfolio", "goals", "market"]
    by_agent = {r["agent"]: r for r in turn["results"]}
    assert by_agent["goals"]["data"]["current_savings"] == pytest.approx(total)   # Portfolio handed its total on
    assert set(by_agent) == {"portfolio", "goals", "market"} and len(llm.prompts) == 1   # one synthesis, not two


def test_a_no_to_news_for_holdings_keeps_a_third_agent_and_drops_the_hand_off(classifier, monkeypatch):
    classifier(scores(("portfolio", 0.9), ("news", 0.95), ("market", 0.9)))
    searched = []
    monkeypatch.setattr(workflow_mod.HoldingsNewsAgent, "handle", lambda self, state: searched.append(1) or {"content": "x"})
    graph = build_graph()
    assert run_turn(graph, "What does the news mean for my holdings, and how is the market?", "t",
                    portfolio=own_portfolio())["approval"]
    turn = resume_turn(graph, False, "t")
    assert turn["agents"] == ["portfolio", "market"] and not searched


def test_order_puts_the_hand_off_first_and_others_after():
    from src.workflow.router import _order

    assert _order(["market", "goals", "portfolio"], "Am I on track for my goal?", []) == (
        ["portfolio", "goals", "market"], "sequential")
    assert _order(["news", "portfolio", "tax_qa"], "news for my holdings", []) == (
        ["portfolio", "news", "tax_qa"], "sequential")
    assert _order(["news", "portfolio", "market"], "news on AAPL", ["AAPL"]) == (["news", "portfolio", "market"], "parallel")
    assert _order(["portfolio", "goals"], "How risky am I? Also save $5,000", []) == (["portfolio", "goals"], "parallel")


def test_source_numbers_never_clash():
    def result(agent, text, count):
        return {"agent": agent, "content": text, "citations": [{"title": f"{agent}{n}"} for n in range(count)]}
    text, sources = merge([result("finance_qa", "A [1][2].", 2), result("news", "B [1]. [link](http://x)", 1)])
    assert "A [1][2]." in text and "B [3]." in text and "[link](http://x)" in text and len(sources) == 3


# --------------------------------------------------------------------------- evaluation


NOTHING_FOUND = {"finance_qa": ("What is an iron condor?", fqa.NOT_FOUND), "tax_qa": ("How is a Zorblatt trust taxed?", fqa.TAX_NOT_FOUND)}


@pytest.fixture
def empty_search(monkeypatch):
    monkeypatch.setattr(fqa.KnowledgeAgent, "_retrieve", lambda self, query, category, tools: ([], "all"))


@pytest.mark.parametrize("agent", list(NOTHING_FOUND))
def test_a_not_found_answer_stands_alone_and_isnt_judged(classifier, judge, empty_search, agent):
    question, answer = NOTHING_FOUND[agent]
    classifier(scores((agent, 0.95, question)))
    llm = judge(verdict(False, question, "market"))
    turn = run_turn(build_graph(), question, "t")
    assert turn["answer"] == answer and turn["agents"] == [agent] and turn["disclaimer"]
    assert llm.prompts == [] and turn["trace"]["evaluation"] == "complete"


def test_a_follow_up_about_the_last_answer_reaches_the_llm_with_that_answer(classifier, judge, monkeypatch):
    said = "An ETF holds many investments [1]. It also trades all day like a stock [1]."
    asked = []

    class Writer:
        def invoke(self, messages):
            asked.append(messages[-1].content)
            return AIMessage(content=said)

    monkeypatch.setattr(fqa, "get_llm", lambda **kw: Writer())
    classifier(scores(("finance_qa", 0.95, "What is an ETF?")), scores(("finance_qa", 0.9, "What is the second point about ETFs?")))
    judge(verdict(), verdict())
    graph = build_graph()
    run_turn(graph, "What is an ETF?", "t")
    turn = run_turn(graph, "Explain your second point more simply", "t")
    assert turn["agents"] == ["finance_qa"] and "<last_answer>" not in asked[0]
    assert "It also trades all day like a stock" in asked[1].split("<sources>")[0]
    assert state_of(graph)["messages"][1].response_metadata == {"agents": ["finance_qa"]}


ABOUT_THE_LAST_ANSWER = [
    "Explain your second point more simply", "Can you explain that in simpler terms?", "What do you mean by that?",
    "What did you mean by your third point?", "Tell me more", "Could you give me an example of that, please?",
    "I don\u2019t understand your last answer.", "Please rephrase the first part", "What does that mean?", "Explain it like I'm five",
]
ABOUT_SOMETHING_ELSE = [
    "Explain bonds more simply", "What do you mean by expense ratio?", "Tell me more about Tesla", "Give me an example of an ETF",
    "How is it taxed?", "What about Microsoft?", "Explain your second point and how is AAPL doing?", "What does diversification mean?",
    "Tell me more about my portfolio", "I don't understand options",
]


def said_before(monkeypatch, classifier, agent="finance_qa", *later):
    """A graph whose last answer came from ``agent``, and the prompts sent to the knowledge agents since."""
    asked = []

    class Writer:
        def invoke(self, messages):
            asked.append(messages[-1].content)
            return AIMessage(content="It holds many investments [1]. It also trades all day [1].")

    monkeypatch.setattr(fqa, "get_llm", lambda **kw: Writer())
    llm = classifier(scores((agent, 0.95, "What is an ETF?"), tickers=["AAPL"] if agent == "market" else []), *later)
    graph = build_graph()
    assert run_turn(graph, "What is an ETF?", "t")["agents"] == [agent]
    asked.clear()
    return graph, asked, llm


@pytest.mark.parametrize("message", ABOUT_THE_LAST_ANSWER)
@pytest.mark.parametrize("agent", ["finance_qa", "tax_qa"])
def test_a_message_about_the_last_answer_goes_back_to_its_writer(monkeypatch, classifier, judge, agent, message):
    judge(verdict())
    graph, asked, llm = said_before(monkeypatch, classifier, agent)   # a second classifier call would fail
    turn = run_turn(graph, message, "t")
    assert turn["agents"] == [agent] and len(llm.prompts) == 1 and turn["trace"]["router"] == "follow_up"
    assert "<conversation>" in asked[0] and "It also trades all day" in asked[0]   # worked out from the answer first
    assert "<last_answer>" in asked[-1]


@pytest.mark.parametrize("message", ABOUT_SOMETHING_ELSE)
def test_a_message_with_its_own_subject_is_still_classified(message):
    assert not router_mod._ABOUT_LAST_RE.fullmatch(message)


def test_a_follow_up_to_any_other_agent_is_still_classified(monkeypatch, classifier, judge):
    judge(verdict(), verdict())
    graph, asked, llm = said_before(monkeypatch, classifier, "market", scores(("finance_qa", 0.9, "What is a price?")))
    turn = run_turn(graph, "Explain your second point more simply", "t")   # that answer may not go back to an LLM
    assert turn["trace"]["router"] == "llm" and len(llm.prompts) == 2
    assert not any("<last_answer>" in a for a in asked)


def test_with_no_earlier_answer_or_no_llm_nothing_changes(monkeypatch, classifier, judge):
    judge(verdict())
    classifier(scores(("finance_qa", 0.4), ("market", 0.4)))
    assert run_turn(build_graph(), "Tell me more", "new")["trace"]["router"] == "llm"
    graph, _, _ = said_before(monkeypatch, classifier)

    def none(**kw):
        raise LLMUnavailable("no key")
    monkeypatch.setattr(router_mod, "get_llm", none)
    assert run_turn(graph, "Explain your second point more simply", "t")["trace"]["router"] == "keyword"


def test_beside_a_not_found_part_only_what_the_others_missed_counts(classifier, judge, empty_search):
    route = scores(("market", 0.95, "What is AAPL at, and its trend?"), ("finance_qa", 0.9, "What is an iron condor?"),
                   tickers=["AAPL"])
    asked = "What is AAPL at, its trend, and what is an iron condor?"

    classifier(route)      # Market really missed the trend, twice: tried again once, then the line
    llm = judge(*[verdict(False, "What is the trend?", "market")] * 2)
    turn = run_turn(build_graph(), asked, "t")
    assert turn["trace"]["evaluation"] == "incomplete" and "may not have covered" in turn["answer"]
    assert fqa.NOT_FOUND in turn["answer"] and len(llm.prompts) == 2
    assert not any("iron condor" in p or fqa.NOT_FOUND in p for p in llm.prompts)

    classifier(route)      # the judge names the part that was already answered with "not found"
    llm = judge(verdict(False, "What is an iron condor?", "finance_qa"))
    turn = run_turn(build_graph(), asked, "t2")
    assert turn["trace"]["evaluation"] == "complete" and "may not have covered" not in turn["answer"] and len(llm.prompts) == 1


def test_a_search_that_couldnt_run_isnt_a_not_found():
    found_nothing = {"agent": "finance_qa", "content": "", "data": {"answer": "none", "passages": []}}
    assert synthesizer.is_not_found(found_nothing)
    assert not synthesizer.is_not_found({**found_nothing, "error": "kb_unavailable"})
    assert not synthesizer.is_not_found({"agent": "finance_qa", "content": fqa.EMPTY_QUESTION, "data": {"answer": "none"}})


def test_a_missing_part_goes_back_once_to_the_right_specialist(classifier, judge):
    classifier(scores(("market", 0.95), tickers=["AAPL"]))
    llm = judge(verdict(False, "How diversified is my portfolio?", "portfolio"), verdict())
    turn = run_turn(build_graph(), "What is AAPL at, and how diversified am I?", "t", portfolio=pf.load_sample("balanced"))
    assert turn["agents"] == ["market", "portfolio"] and len(llm.prompts) == 2 and turn["trace"]["evaluation"] == "complete"


def test_a_second_try_replaces_the_first_and_there_is_never_a_third(classifier, judge):
    classifier(scores(("market", 0.95), tickers=["AAPL"]))
    llm = judge(verdict(False, "What was the 6 month trend?"), verdict(False, "What was the 6 month trend?"))
    turn = run_turn(build_graph(), "What is AAPL at?", "t")
    assert turn["agents"] == ["market"] and len(turn["results"]) == 1 and len(llm.prompts) == 2
    assert turn["trace"]["evaluation"] == "incomplete" and "may not have covered" in turn["answer"]


@pytest.mark.parametrize("source,own", [("upload", True), ("sample", False)])
def test_every_llm_call_in_a_turn_knows_whether_the_users_own_portfolio_is_loaded(classifier, monkeypatch, source, own):
    # Gemini's free tier may learn from prompts, so get_llm leaves it out of such a turn; the specialists
    # run in worker threads, so they must see it too.
    from src.agents import market as market_mod
    from src.core.base_agent import own_data

    seen = []
    llm = classifier(scores(("market", 0.95), ("news", 0.9), tickers=["AAPL"]))
    monkeypatch.setattr(router_mod, "get_llm", lambda temperature=None, **kw: (seen.append(("router", own_data.get())), llm)[1])

    def no_llm(*args, **kwargs):
        seen.append(("market", own_data.get()))
        raise LLMUnavailable("test")
    monkeypatch.setattr(market_mod, "get_llm", no_llm)
    portfolio = own_portfolio() if own else pf.load_sample("balanced")
    run_turn(build_graph(), "How is Apple doing?", "t", portfolio=portfolio)
    assert seen and {s for _, s in seen} == {own} and {"router", "market"} <= {who for who, _ in seen}
    assert own_data.get() is False   # nothing leaks into the next turn


def test_a_part_with_a_quote_counts_as_answered_whatever_the_judge_says(classifier, judge):
    # Found in the live run: the judge called a diversification score missing that the answer gave.
    classifier(scores(("market", 0.95), tickers=["AAPL"]))
    llm = judge(verdict(False, "What is the trend?", "market", parts=[("price", "AAPL is $5"), ("trend", "up 3%")]))
    turn = run_turn(build_graph(), "What is AAPL at, and its trend?", "t")
    assert turn["trace"]["evaluation"] == "complete" and len(llm.prompts) == 1 and "may not have covered" not in turn["answer"]


def test_a_link_that_only_describes_the_answer_is_dropped(monkeypatch, judge):
    judge(verdict(link="The answer provides both the price and your portfolio's mix."),
          verdict(link="The price of AAPL is provided alongside details about your portfolio."),
          verdict(link="One company's price moves on its own news, while your mix looks at everything you own."))
    results = [{"agent": "market", "content": "AAPL is 5.", "citations": []}]
    assert [synthesizer.evaluate("q", results)[0].link for _ in range(3)] == [
        "", "", "One company's price moves on its own news, while your mix looks at everything you own."]


def test_a_part_without_a_quote_is_still_missing(classifier, judge):
    classifier(scores(("market", 0.95), tickers=["AAPL"]))
    judge(verdict(False, "What is the trend?", "market", parts=[("price", "AAPL is $5"), ("trend", "")]),
          verdict(False, "What is the trend?", "market", parts=[("price", "AAPL is $5"), ("trend", " ")]))
    assert run_turn(build_graph(), "What is AAPL at, and its trend?", "t")["trace"]["evaluation"] == "incomplete"


def test_the_evaluation_judges_the_whole_question_a_reply_answers(classifier, judge):
    # Found in the live run: "$400,000, in 6 years" alone looked like a question the goal plan hadn't answered.
    classifier(scores(("market", 0.95, "What is Apple's stock trading at?"), tickers=["AAPL"]))
    llm = judge(verdict())
    run_turn(build_graph(), "And Apple?", "t")
    assert "<question>\nWhat is Apple's stock trading at?\n</question>" in llm.prompts[0]
    assert "\nAnd Apple?\n" not in llm.prompts[0]


@pytest.mark.parametrize("agent", ["finance_qa", "tax_qa", "out_of_scope"])
def test_a_missing_part_is_never_sent_to_a_mock(classifier, judge, agent):
    classifier(scores(("market", 0.95), tickers=["AAPL"]))
    judge(verdict(False, "How is it taxed?", agent))
    turn = run_turn(build_graph(), "What is AAPL at?", "t")
    assert turn["agents"] == ["market"] and "may not have covered" in turn["answer"]


@pytest.mark.parametrize("error", [LLMUnavailable("no key"), ValueError("bad")])
def test_a_failed_evaluation_never_stops_the_answer(classifier, judge, error):
    classifier(scores(("market", 0.95), tickers=["AAPL"]))
    judge(error)
    turn = run_turn(build_graph(), "What is AAPL at?", "t")
    assert turn["answer"].startswith("**AAPL**") and turn["trace"]["evaluation"] == "skipped"


def test_questions_to_the_user_and_buttons_are_not_judged(classifier, judge):
    classifier(scores(("goals", 0.95)))
    llm = judge()
    graph = build_graph()
    run_turn(graph, "Help me plan a savings goal", "t")
    turn = run_button(graph, "recent_news", "t", query="News?", tickers=["AAPL"])
    assert not llm.prompts and turn["trace"]["evaluation"] == "complete"


@pytest.mark.parametrize("link", ["You should buy more of it.", "It rose 99.9% in your portfolio."])
def test_a_linking_sentence_with_advice_or_a_new_figure_is_dropped(judge, link):
    judge(verdict(link=link))
    found, _ = synthesizer.evaluate("q", [{"agent": "market", "content": "AAPL is 5.", "citations": []}])
    assert found.link == ""


def test_the_evaluation_waits_less_and_never_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FAKE")
    get_settings.cache_clear()
    llm = get_llm(temperature=0, timeout=10)
    assert llm.request_timeout == 10 and llm.max_retries == 0 and get_llm().max_retries == get_settings().max_retries


# --------------------------------------------------------------------------- output guard


@pytest.mark.parametrize("bad", [
    "If you need it soon, you might want to reduce your stock holdings.", "It may be wise to sell.",
    "You could consider selling some shares.", "You should buy more Apple.", "I'd recommend selling it.", "Now is a great time to buy.", "The stock will rise.",
    "Consider buying more VTI.", "You could consider adding bonds to your portfolio.", "If you're young, consider buying stocks.",
    "I think AAPL is a strong choice for you.", "It may be wise to sell your emergency fund and buy stocks.",
    "It's a strong buy.", "You shouldn't sell now.", "**The price** is going to double!", "It offers guaranteed returns.",
])
def test_advice_and_predictions_are_taken_out(bad):
    assert clean(f"AAPL closed at $5. {bad} Past moves vary.") == ("AAPL closed at $5. Past moves vary.", True)


@pytest.mark.parametrize("fine", [
    "Nobody knows whether the stock will rise.", "Should you buy it?", "When interest rates rise, bond prices will fall.",
    "I can't tell you if you should buy it.", "These figures aren't a recommendation to buy or sell anything.",
    "It's best to keep an emergency fund.", "You might want to have an emergency fund first.",   # a bank account, not a trade
    "Some investors consider buying bonds as they near retirement.", "Adding bonds to a portfolio can lower its swings.",
    "Whether an ETF is a good choice for you depends on your goals.", "Consider how long you can leave the money invested.",
    "Returns aren't guaranteed.", "Your savings will grow to $5,000.", "A drop doesn't mean the price will recover.",
])
def test_teaching_is_left_alone(fine):
    assert clean(fine) == (fine, False)


def test_the_guard_covers_chat_and_buttons_and_says_so(monkeypatch):
    monkeypatch.setattr(workflow_mod.NewsAgent, "handle", lambda self, state: {
        "content": "Sales rose [1]. You should buy it. See [7].", "citations": [{"title": "T"}], "data": {"summary": "llm"}})
    turn = run_button(build_graph(), "recent_news", "t", query="News?", tickers=["AAPL"])
    shown = turn["results"][0]["content"]
    assert shown == f"Sales rose [1]. See .\n\n{ADVICE_NOTE}" and turn["answer"] == shown


def test_real_answers_pass_the_guard_unchanged():
    """Every template the four agents write without an LLM."""
    graph, portfolio = build_graph(), pf.load_sample("balanced")
    for n, question in enumerate(["What is AAPL trading at?", "How's the market doing?", "I want $50,000 in 2 years at 9% return",
                                  "How diversified is my portfolio?", "Any market news today?"]):
        turn = run_turn(graph, question, f"t{n}", portfolio=portfolio)
        assert ADVICE_NOTE not in turn["answer"] and turn["agents"], question
    metrics = pf.analyze_portfolio(portfolio)
    assert clean(pf.watch_points(metrics, "conservative"))[1] is False


# --------------------------------------------------------------------------- permission for the user's own holdings


def press(graph, portfolio, thread="t"):
    return run_button(graph, "explain_portfolio", thread, query="Explain my portfolio", portfolio=portfolio,
                      details={"portfolio_metrics": pf.analyze_portfolio(portfolio)})


@pytest.fixture
def analyst(monkeypatch):
    runs = []
    monkeypatch.setattr(workflow_mod.PortfolioAnalyst, "handle", lambda self, state: runs.append(1) or {"content": "Explained."})
    return runs


def test_a_sample_needs_no_permission(analyst):
    assert press(build_graph(), pf.load_sample("balanced"))["results"][0]["content"] == "Explained."


@pytest.mark.parametrize("source", ["upload", "manual"])
def test_the_users_own_portfolio_asks_first_then_once_per_portfolio(analyst, source):
    graph, mine = build_graph(), own_portfolio(source)
    turn = press(graph, mine)
    assert turn["approval"] and turn["answer"] == PERMISSION_QUESTION and not analyst
    assert resume_turn(graph, True, "t")["results"][0]["content"] == "Explained."
    assert "approval" not in press(graph, mine) and len(analyst) == 2
    changed = {**mine, "holdings": mine["holdings"][1:]}
    assert press(graph, changed)["approval"]


def test_saying_no_sends_nothing_and_still_gives_a_result(analyst):
    graph = build_graph()
    press(graph, own_portfolio())
    turn = resume_turn(graph, False, "t")
    assert [(r["agent"], r["content"], r["error"]) for r in turn["results"]] == [("portfolio", KEPT_LOCAL_ANSWER, "kept_local")]
    assert turn["disclaimer"] and not analyst
    assert press(graph, own_portfolio())["approval"]   # a no isn't remembered


def test_news_for_the_users_own_holdings_asks_first_and_a_no_keeps_the_figures(classifier, monkeypatch):
    classifier(*[scores(("portfolio", 0.9), ("news", 0.95))] * 2)
    monkeypatch.setattr(workflow_mod.HoldingsNewsAgent, "handle", lambda self, state: {"content": "News for them."})
    graph = build_graph()
    for allowed, agents in ((False, ["portfolio"]), (True, ["portfolio", "news"])):
        assert run_turn(graph, "What does the news mean for my holdings?", "t", portfolio=own_portfolio())["approval"]
        assert resume_turn(graph, allowed, "t")["agents"] == agents


def test_another_question_while_the_app_waits_is_simply_answered(classifier):
    classifier(scores(("portfolio", 0.9), ("news", 0.95)), scores(("market", 0.95), tickers=["AAPL"]))
    graph = build_graph()
    run_turn(graph, "What does the news mean for my holdings?", "t", portfolio=own_portfolio())
    assert run_turn(graph, "What is AAPL at?", "t")["agents"] == ["market"]
    late = resume_turn(graph, True, "t")
    assert late["answer"] == workflow_mod.WORKFLOW_ERROR_ANSWER and late["disclaimer"]   # nothing is waiting any more


def test_the_judge_never_sees_the_users_own_portfolio_without_a_yes(classifier, judge, answerer):
    classifier(scores(("portfolio", 0.95)))
    llm = judge()
    graph = build_graph()
    assert run_turn(graph, "How diversified is my portfolio?", "t", portfolio=own_portfolio())["approval"]
    turn = resume_turn(graph, False, "t")
    assert turn["agents"] == ["portfolio"] and not llm.prompts and turn["trace"]["evaluation"] == "skipped"
    assert not answerer.prompts and turn["answer"].startswith("Here's what the numbers say")


# --------------------------------------------------------------------------- the Portfolio agent's answer in Chat


class AnswerLLM:
    def __init__(self, text="Your largest holding is VTI, at 40% of the portfolio.", error=None):
        self.text, self.error, self.prompts = text, error, []

    def invoke(self, messages):
        self.prompts.append("\n".join(m.content for m in messages))
        if self.error:
            raise self.error
        return AIMessage(content=self.text, usage_metadata={"input_tokens": 300, "output_tokens": 40, "total_tokens": 340})


@pytest.fixture
def answerer(monkeypatch):
    llm = AnswerLLM()
    monkeypatch.setattr(pf, "get_llm", lambda temperature=None, **kw: llm)
    return llm


def test_a_portfolio_question_gets_a_short_answer_above_the_same_figures(classifier, answerer):
    classifier(scores(("portfolio", 0.95, "What is my largest holding?")))
    sample = pf.load_sample("balanced")
    big = max(sample["holdings"], key=lambda h: h["value"])
    total = sum(h["value"] for h in sample["holdings"])
    answerer.text = f"Your largest holding is {big['ticker']}, at {big['value'] / total * 100:.0f}% of the portfolio."
    turn = run_turn(build_graph(), "Biggest one?", "t", portfolio=sample)
    [result] = turn["results"]
    assert result["content"].startswith(answerer.text + "\n\nHere's what the numbers say")
    assert result["data"]["explanation"] == "llm" and result["usage"]["input_tokens"] == 300
    prompt = answerer.prompts[0]
    assert "<question>\nWhat is my largest holding?\n</question>" in prompt   # the classifier's full question
    assert "Each holding's share of the portfolio: " + big["ticker"] in prompt
    assert "$" not in prompt and sample["name"] not in prompt                   # shares only, never amounts or the name


@pytest.mark.parametrize("others,question,fixed", [
    (["goals"], "Is my portfolio on track for my $200,000 retirement goal in 20 years?", True),
    (["news"], "What does today's news mean for my holdings?", False),
    (["goals"], "How risky is my portfolio? Also help me save $200,000 in 20 years", False),   # side by side, no hand-off
    ([], "Is my portfolio on track for retirement?", False),
])
def test_only_a_hand_off_to_goals_hides_the_users_question_from_portfolio(classifier, answerer, others, question, fixed):
    """Goal Planning answers it next, so Portfolio saying it can't tell would contradict the part below."""
    classifier(scores(("portfolio", 0.95, question), *((a, 0.9) for a in others)))
    turn = run_turn(build_graph(), question, "t", portfolio=pf.load_sample("balanced"))
    assert set(turn["agents"]) == {"portfolio", *others}
    [prompt] = answerer.prompts
    assert pf.ANSWER_INSTRUCTIONS in prompt
    assert (f"<question>\n{pf.HAND_OFF_QUESTION}\n</question>" in prompt) == fixed
    assert (question in prompt) != fixed and ("on track" in prompt) == ("on track" in question and not fixed)


def test_the_users_own_portfolio_reaches_the_llm_only_after_a_yes(classifier, answerer, monkeypatch):
    monkeypatch.setattr(pf, "has_only_known_numbers", lambda text, facts: True)
    classifier(*[scores(("portfolio", 0.95))] * 2)
    graph = build_graph()
    for allowed in (False, True):
        assert run_turn(graph, "How diversified am I?", "t", portfolio=own_portfolio())["approval"]
        turn = resume_turn(graph, allowed, "t")
        assert turn["agents"] == ["portfolio"] and len(answerer.prompts) == int(allowed)
        assert turn["answer"].startswith(answerer.text) == allowed


def test_a_no_keeps_the_portfolio_local_but_still_answers_the_other_part(classifier, answerer):
    classifier(scores(("market", 0.95), ("portfolio", 0.9), tickers=["AAPL"]))
    graph = build_graph()
    assert run_turn(graph, "What is AAPL at, and how diversified am I?", "t", portfolio=own_portfolio())["approval"]
    turn = resume_turn(graph, False, "t")
    assert set(turn["agents"]) == {"market", "portfolio"} and not answerer.prompts


@pytest.mark.parametrize("text,error", [("About 73% of it is in stocks.", None), ("", None),
                                        ("x", LLMUnavailable("no key"))])
def test_a_made_up_figure_an_empty_reply_or_no_llm_leaves_the_figures_alone(classifier, answerer, text, error):
    answerer.text, answerer.error = text, error
    classifier(scores(("portfolio", 0.95)))
    turn = run_turn(build_graph(), "How much is in stocks?", "t", portfolio=pf.load_sample("balanced"))
    assert turn["results"][0]["content"].startswith("Here's what the numbers say")
    assert turn["results"][0]["data"]["explanation"] == "none"


# --------------------------------------------------------------------------- in the app


def app():
    at = AppTest.from_file("../src/web_app/app.py", default_timeout=60)
    at.session_state["profile"], at.session_state["profile_saved"] = json.loads(json.dumps(SAMPLE_PROFILE)), True
    return at


def test_the_chat_tab_offers_the_choices_as_buttons(classifier):
    classifier(scores(("portfolio", 0.4), ("goals", 0.35)))
    at = app().run()
    at.chat_input[0].set_value("Is it going well?").run()
    at.button(key="choice_My portfolio").click().run()
    assert not at.exception
    last = at.session_state["chat_history"][-1]["turn"]
    assert last["agents"] == ["portfolio"] and not any((b.key or "").startswith("choice_") for b in at.button)


def test_the_chat_shows_the_message_without_its_private_number(classifier):
    classifier(scores(("market", 0.95), tickers=["AAPL"]))
    at = app().run()
    at.chat_input[0].set_value("My SSN is 123-45-6789. What is AAPL at?").run()
    assert at.session_state["chat_history"][0]["content"] == "My SSN is [removed]. What is AAPL at?"


@pytest.mark.parametrize(("button", "kept"), [("portfolio_explain", "portfolio_explanation"),
                                              ("portfolio_market_update", "portfolio_update")])
@pytest.mark.parametrize("answer", ["yes", "no"])
def test_the_portfolio_tab_asks_before_using_the_users_own_holdings(button, kept, answer, analyst):
    at = app()
    at.session_state["loaded_portfolio"] = own_portfolio()
    at.run()
    at.button(key=button).click().run()
    where = {"portfolio_explain": "explain_portfolio", "portfolio_market_update": "market_update"}[button]
    assert not at.exception and any("a portfolio you added yourself" in m.value for m in at.markdown)
    at.button(key=f"permission_{answer}_{where}").click().run()
    assert not at.exception and "permission" not in at.session_state
    shown = " ".join(m.value for m in at.markdown)
    assert ("Nothing was sent" in shown) == (answer == "no") and at.session_state[kept]


def test_chat_asks_permission_too(classifier, monkeypatch):
    classifier(scores(("portfolio", 0.9), ("news", 0.95)))
    at = app()
    at.session_state["loaded_portfolio"] = own_portfolio()
    at.run()
    at.chat_input[0].set_value("What does the news mean for my holdings?").run()
    at.button(key="permission_no_chat").click().run()
    assert not at.exception and at.session_state["chat_history"][-1]["turn"]["agents"] == ["portfolio"]
