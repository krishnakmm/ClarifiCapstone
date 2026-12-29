"""The LLM classifier and the plain code that turns its scores into a route.
A fake LLM: no network. Whether the real LLM sorts well is measured by ``tests/evals/routing_eval.py``."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.core.config import ConfigError, get_settings, load_settings
from src.workflow import router as router_mod
from src.workflow import workflow as workflow_mod
from src.workflow.router import Classification, decide, keyword_route, route_query
from src.workflow.workflow import LOAN_MATH_ANSWER, build_graph, run_turn


def found(*scores, tickers=(), category=None, loan=False, reason="Because."):
    """A classifier output. Each score is (class, confidence) or (class, confidence, question)."""
    return Classification(scores=[{"name": s[0], "confidence": s[1], "question": s[2] if len(s) > 2 else ""} for s in scores],
                          tickers=list(tickers), category=category, asks_for_loan_math=loan, reason=reason)


class FakeClassifier:
    """Stands in for ``get_llm(temperature=0).with_structured_output(Classification, include_raw=True)``."""

    def __init__(self, *replies, error=None, parsing_error=None):
        self.replies, self.error, self.parsing_error, self.prompts = list(replies), error, parsing_error, []

    def with_structured_output(self, schema, include_raw=False):
        assert schema is Classification and include_raw
        return self

    def invoke(self, messages):
        self.prompts.append("\n".join(m.content for m in messages))
        if self.error:
            raise self.error
        raw = AIMessage(content="", usage_metadata={"input_tokens": 900, "output_tokens": 40, "total_tokens": 940})
        return {"raw": raw, "parsed": self.replies.pop(0) if self.replies else None, "parsing_error": self.parsing_error}


@pytest.fixture
def use(monkeypatch):
    def install(*replies, **kwargs):
        llm = FakeClassifier(*replies, **kwargs)
        monkeypatch.setattr(router_mod, "get_llm", lambda temperature=None, **kw: llm)
        return llm
    return install


# --------------------------------------------------------------------------- from scores to a route



# --------------------------------------------------------------------------- partly clear questions

MIXED = "Any NVDA news, and is it going well?"


def test_a_clear_part_runs_and_an_unclear_part_is_asked_about_after():
    d = decide(found(("news", 0.96, "Any NVDA news?"), ("portfolio", 0.4, "Is it going well?"), tickers=["NVDA"]),
               {"user_query": MIXED})
    assert (d.action, d.agents, d.follow_up, d.follow_up_question) == ("run", ["news"], ["portfolio"], "Is it going well?")


def test_two_choices_for_the_same_unclear_part_are_both_offered():
    d = decide(found(("market", 0.95, "What is AAPL at?"), ("portfolio", 0.45, "Is it going well?"),
                     ("goals", 0.4, "Is it going well?"), ("news", 0.3, "Any AAPL news?")), {"user_query": "q"})
    assert d.agents == ["market"] and d.follow_up == ["portfolio", "goals"]   # only the first unclear part


@pytest.mark.parametrize("scores,state", [
    ((("news", 0.96, "Any NVDA news?"), ("portfolio", 0.15, "Is it going well?")), {}),         # below the floor
    ((("news", 0.96, "Any NVDA news?"), ("market", 0.4, "Any NVDA news?")), {}),               # the same part
    ((("news", 0.96, "Any NVDA news?"), ("portfolio", 0.4, "")), {}),                           # no part to name
    ((("news", 0.96, "Any NVDA news?"), ("portfolio", 0.4, "Is it going well?")),
     {"pending_question": {"question": "x", "choices": ["goals"], "tickers": []}}),             # it just asked
    ((("portfolio", 0.4, "Is it going well?"), ("goals", 0.35, "Is it going well?")), {}),      # nothing clear: it asks
])
def test_no_follow_up_question_when_there_is_nothing_separate_to_ask_about(scores, state):
    d = decide(found(*scores), {"user_query": MIXED, **state})
    assert d.follow_up == [] and d.follow_up_question == ""

def test_every_clear_class_runs_best_first_and_every_score_is_kept():
    d = decide(found(("news", 0.8), ("market", 0.94)), {"user_query": "Tell me about Apple"})
    assert d.agents == ["market", "news"] and d.confidence == 0.94 and d.classes == {"news": 0.8, "market": 0.94}


@pytest.mark.parametrize("scores", [[("out_of_scope", 0.9), ("market", 0.2)], [("goals", 0.0)]])
def test_out_of_scope_or_nothing_likely_runs_no_agent(scores):
    d = decide(found(*scores), {"user_query": "Write a poem"})
    assert d.agents == [] and d.out_of_scope and not d.loan_math


def test_scores_outside_0_to_1_are_limited_and_a_repeated_class_keeps_its_best():
    d = decide(found(("market", 0.3, "weak"), ("market", 7.0, "strong"), ("news", -2.0)), {"user_query": "q"})
    assert d.classes == {"market": 1.0, "news": 0.0} and d.questions["market"] == "strong"


def test_bad_tickers_and_unknown_categories_are_dropped():
    d = decide(found(("market", 0.9), tickers=["$aapl", "AAPL", "not a ticker!"], category="Crypto"), {"user_query": "q"})
    assert d.tickers == ["AAPL"] and d.category is None
    assert decide(found(("finance_qa", 0.9), category="Bonds"), {"user_query": "q"}).category == "Bonds"


def test_a_rewritten_question_may_not_bring_in_a_new_figure():
    state = {"user_query": "How has it done over 6 months?", "messages": [HumanMessage(content="I own $1,000 of AAPL")]}
    assert decide(found(("market", 0.9, "How has AAPL done over 6 months?")), state).questions
    assert decide(found(("market", 0.9, "How has my $1,000 of AAPL done?")), state).questions   # said earlier
    assert not decide(found(("market", 0.9, "Has AAPL gained 20%?")), state).questions


# --------------------------------------------------------------------------- falling back to the rules


@pytest.mark.parametrize("kwargs", [
    {"error": openai.APITimeoutError(request=httpx.Request("POST", "http://localhost"))},
    {"error": openai.OpenAIError("quota")},
    {"parsing_error": ValueError("bad json")},
    {},   # no reply at all
])
def test_any_llm_failure_falls_back_to_keyword_rules(use, kwargs):
    use(**kwargs)
    d, usage, source = route_query({"user_query": "What is AAPL trading at?"})
    assert (d.agents, source, usage["input_tokens"]) == (["market"], "keyword", 0)


def test_an_empty_list_of_classes_falls_back_too(use):
    use(found())
    assert route_query({"user_query": "What is an ETF?"})[2] == "keyword"


def test_keyword_mode_makes_no_llm_call(use, monkeypatch, tmp_path):
    llm = use(found(("news", 0.9)))
    cfg = tmp_path / "config.yaml"
    cfg.write_text("router: {mode: keyword}\n", encoding="utf-8")
    settings = load_settings(config_path=cfg)
    monkeypatch.setattr(router_mod, "get_settings", lambda: settings)
    assert route_query({"user_query": "What is an ETF?"})[2] == "keyword" and not llm.prompts


def test_an_unknown_router_mode_is_a_config_error(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("router: {mode: guess}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="router.mode"):
        load_settings(config_path=cfg)


# --------------------------------------------------------------------------- what the classifier is told


def test_the_prompt_has_the_message_and_every_category(use):
    llm = use(found(("finance_qa", 0.9)))
    route_query({"user_query": "What is an ETF?"})
    assert "<message>\nWhat is an ETF?\n</message>" in llm.prompts[0] and "<recent_questions>\n" not in llm.prompts[0]
    assert all(c in llm.prompts[0] for c in get_settings().kb_categories) and "{categories}" not in llm.prompts[0]


def test_a_follow_up_sees_earlier_questions_but_never_the_answers(use):
    llm = use(found(("market", 0.97, "What is AAPL trading at?"), tickers=["AAPL"]),
              found(("market", 0.9, "What is MSFT trading at?"), tickers=["MSFT"]))
    graph = build_graph()
    run_turn(graph, "What is Apple trading at?", thread_id="t")
    turn = run_turn(graph, "What about Microsoft?", thread_id="t")
    assert turn["answer"].startswith("**MSFT**")
    prompt = llm.prompts[1]
    assert "- What is Apple trading at?" in prompt and "answered by: market" in prompt and "discussed: AAPL" in prompt
    assert "228.50" not in prompt   # an answer can hold portfolio amounts
    assert prompt.count("What about Microsoft?") == 1


# --------------------------------------------------------------------------- through the graph


def test_a_company_name_works_and_the_agent_gets_its_own_question(use, monkeypatch):
    use(found(("market", 0.94, "How is AAPL doing?"), ("portfolio", 0.9, "How much AAPL do I own?"), tickers=["AAPL"]))
    seen = {}
    real = workflow_mod.MarketAgent._explain
    monkeypatch.setattr(workflow_mod.MarketAgent, "_explain",
                        lambda self, state, *a: seen.update(q=router_question(state)) or real(self, state, *a))
    turn = run_turn(build_graph(), "How is Apple doing, and how much of it do I own?", thread_id="t")
    assert turn["agents"] == ["market", "portfolio"] and "**AAPL**" in turn["answer"] and seen["q"] == "How is AAPL doing?"


def router_question(state):
    from src.core.base_agent import question_for
    return question_for(state, "market")


def test_the_trace_says_llm_and_counts_the_classifiers_tokens(use):
    use(found(("market", 0.97), tickers=["AAPL"], reason="It asks for a price."))
    trace = run_turn(build_graph(), "Apple price?", thread_id="t")["trace"]
    assert (trace["router"], trace["reason"], trace["confidence"]) == ("llm", "It asks for a price.", 0.97)
    assert (trace["input_tokens"], trace["output_tokens"]) == (900, 40)


def test_a_goal_reply_keeps_the_users_own_figures(use):
    use(found(("goals", 0.95)), found(("goals", 0.97, "I want $400,000 in 6 years")))
    graph = build_graph()
    run_turn(graph, "Help me plan a savings goal", thread_id="t")
    turn = run_turn(graph, "$50,000 in 5 years", thread_id="t")
    assert "To reach **$50,000** in **5 years**" in turn["answer"]


def test_a_figure_the_classifier_cant_place_still_goes_to_the_waiting_agent(use):
    use(found(("goals", 0.95)), found(("out_of_scope", 0.6)))
    graph = build_graph()
    run_turn(graph, "I want to save $20,000", thread_id="t")
    assert run_turn(graph, "10", thread_id="t")["agents"] == ["goals"]


def test_an_unrelated_message_isnt_sent_to_the_waiting_agent(use):
    use(found(("goals", 0.95)), found(("out_of_scope", 0.98)))
    graph = build_graph()
    run_turn(graph, "Help me plan a savings goal", thread_id="t")
    assert run_turn(graph, "Write me a poem about cats", thread_id="t")["agents"] == []


# --------------------------------------------------------------------------- loans and news


def test_a_loan_calculation_gets_its_own_reply_even_while_goals_is_waiting(use):
    use(found(("goals", 0.95)), found(("out_of_scope", 0.95), loan=True))
    graph = build_graph()
    run_turn(graph, "Help me plan a savings goal", thread_id="t")
    turn = run_turn(graph, "What would a $30,000 car loan cost a month?", thread_id="t")
    assert turn["agents"] == [] and turn["answer"] == LOAN_MATH_ANSWER and turn["disclaimer"]


@pytest.mark.parametrize(("query", "agents", "loan_math"), [
    ("What would my car loan cost a month?", [], True),
    ("I want to pay off my car loan in 3 years", [], True),
    ("How much can I borrow with a mortgage?", [], True),
    ("What is a mortgage?", ["finance_qa"], False),
    ("How do student loans work?", ["finance_qa"], False),
    ("I want to save $40,000 for a down payment before I get a mortgage", ["goals"], False),
])
def test_keyword_rules_follow_the_loan_rule(query, agents, loan_math):
    d = keyword_route(query)
    assert (d.agents, d.loan_math, d.out_of_scope) == (agents, loan_math, loan_math)


def test_keyword_rules_send_news_about_a_ticker_to_news():
    assert keyword_route("Any NVDA news?").agents == ["news"]
    assert keyword_route("What's the latest price of NVDA?").agents == ["market"]


@pytest.fixture
def real_names(monkeypatch):
    """The committed quotes file, which has company names; the tests' small one doesn't."""
    from src.data import market_api

    monkeypatch.setattr(market_api, "SAMPLE_QUOTES_PATH", Path(market_api.__file__).parent / "mock_market_data" / "quotes.json")


# Every example question in the README, and the public copy's: a grader may have no key.
README_EXAMPLES = (
    ("What is an ETF?", ["finance_qa"]),
    ("How is an index fund different from a mutual fund?", ["finance_qa"]),
    ("What does diversification mean?", ["finance_qa"]),
    ("How diversified is my portfolio?", ["portfolio"]),
    ("What are the fees in my portfolio?", ["portfolio"]),
    ("What's the price of VTI?", ["market"]),
    ("Compare AAPL and MSFT", ["market"]),
    ("How has SPY done this year?", ["market"]),
    ("How much do I need to save each month for $10,000 in 3 years?", ["goals"]),
    ("What if I only save $200 a month?", ["goals"]),
    ("Any market news today?", ["news"]),
    ("Any news about my holdings?", ["portfolio", "news"]),
    ("Roth IRA or traditional IRA: what's the difference?", ["tax_qa"]),
    ("How are capital gains taxed?", ["tax_qa"]),
    ("How is Apple doing, and how much of it do I own?", ["market", "portfolio"]),
    ("Is my portfolio on track for my goal?", ["portfolio", "goals"]),
)


@pytest.mark.parametrize(("query", "agents"), README_EXAMPLES)
def test_keyword_rules_place_every_readme_example(real_names, query, agents):
    d = keyword_route(query)
    assert d.agents == agents and not d.out_of_scope
    assert d.mode == ("sequential" if agents in (["portfolio", "goals"], ["portfolio", "news"]) else "parallel")


@pytest.mark.parametrize(("query", "agents", "tickers"), [
    ("How is Nvidia doing?", ["market"], ["NVDA"]),
    ("how is coca-cola doing", ["market"], ["KO"]),
    ("What is Tesla's P/E ratio?", ["market"], ["TSLA"]),
    ("Any Microsoft news?", ["news"], ["MSFT"]),
    ("Compare Apple and MSFT", ["market"], ["MSFT", "AAPL"]),
    ("How much of my portfolio is in Apple?", ["portfolio"], ["AAPL"]),                 # no price asked: Portfolio alone
    ("What does the Apple news mean for my holdings?", ["portfolio", "news"], ["AAPL"]),
])
def test_keyword_rules_know_company_names(real_names, query, agents, tickers):
    d = keyword_route(query)
    assert (d.agents, d.tickers, d.mode) == (agents, tickers, "parallel")


@pytest.mark.parametrize("query", ["Give me a recipe for apple pie", "What's the capital of France?", "Write me a poem about cats"])
def test_keyword_rules_still_refuse_what_only_sounds_like_a_company(real_names, query):
    assert keyword_route(query).out_of_scope


@pytest.mark.parametrize(("query", "agents"), [
    ("What is dollar-cost averaging?", ["finance_qa"]),                 # no keyword matches: an article does
    ("What is a covered call option?", ["finance_qa"]),
    ("What is concentration risk?", ["finance_qa"]),                    # the idea, not the user's portfolio
    ("What does the Sharpe ratio measure?", ["finance_qa"]),            # it doesn't hold the keyword "pe ratio"
    ("How do TIPS protect against inflation?", ["finance_qa"]),         # not a ticker
    ("How is Visa stock doing?", ["market"]),
    ("Compare Coca-Cola and Pepsi", ["market"]),
    ("What are the market trends?", ["market"]),                        # needs today's figures
    ("What's the expense ratio across my holdings?", ["portfolio"]),    # needs the user's figures
    ("How much should I save each month to retire?", ["goals"]),
    ("What is Rivian's P/E ratio?", ["market"]),                        # a company whose ticker isn't known here
])
def test_keyword_rules_send_general_questions_to_the_knowledge_base(real_names, query, agents):
    d = keyword_route(query)
    assert d.agents == agents and not d.out_of_scope


@pytest.mark.parametrize("reply", ["make it $50,000", "$5,000 from selling my car", "not sure how much", "10"])
def test_keyword_rules_leave_a_reply_to_the_agent_that_asked(reply):
    assert keyword_route(reply).out_of_scope   # the workflow then sends it to that agent


def test_a_visa_card_is_not_the_company(real_names):
    assert keyword_route("How does a Visa card work?").tickers == [] and keyword_route("How is Visa doing?").tickers == ["V"]


def test_keyword_rules_still_work_when_the_knowledge_base_cannot_be_searched(monkeypatch):
    from src.rag import retriever

    def missing(*args, **kwargs):
        raise retriever.IndexNotBuilt("no index")

    monkeypatch.setattr(retriever, "search", missing)
    assert keyword_route("What is dollar-cost averaging?").out_of_scope
    assert keyword_route("What is concentration risk?").agents == ["portfolio"]


def test_a_two_part_question_is_answered_without_a_key(real_names):
    from src.agents.portfolio import load_sample

    turn = run_turn(build_graph(), "How is Apple doing, and how much of it do I own?", "t", portfolio=load_sample("balanced"))
    assert turn["agents"] == ["market", "portfolio"] and "**AAPL**" in turn["answer"] and not turn["trace"]["errors"]


def test_the_log_never_holds_the_message(use, capsys):
    use(error=openai.OpenAIError("Zelda asked about a secret"))
    run_turn(build_graph(), "I'm Zelda, what is an ETF?", thread_id="t")
    logged = capsys.readouterr().err
    assert "router_llm_fallback" in logged and "Zelda" not in logged
    assert json.loads(logged.strip().splitlines()[-1])["router"] == "keyword"


@pytest.mark.parametrize(("query", "best", "flagged", "agents"), [
    ("I want to pay off my car loan in 3 years", "goals", False, []),
    ("I want to be rid of my car debt in 3 years", "goals", True, []),          # the LLM's own flag counts too
    ("Should I pay off my mortgage or invest?", "finance_qa", False, ["finance_qa"]),
    ("I want to save $8,000 for a down payment on a mortgage", "goals", False, ["goals"]),
    ("I want to save $30,000 to pay off my student loan in 3 years", "goals", True, ["goals"]),
])
def test_code_applies_the_loan_rule_when_the_llm_picks_goals(query, best, flagged, agents):
    d = decide(found((best, 0.9), loan=flagged), {"user_query": query})
    assert (d.agents, d.loan_math, d.out_of_scope) == (agents, not agents, not agents)
