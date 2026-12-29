"""Finance Q&A and Tax Education answers from the knowledge base.

Unit tests fake the search and the LLM; the graph tests run real turns with the shared offline retriever
from ``tests/conftest.py`` (the committed articles, the fake embedder).
"""
from __future__ import annotations

import dataclasses
import json

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents import finance_qa as fqa
from src.agents.tax import TaxAgent
from src.core.base_agent import LLMUnavailable
from src.core.config import get_settings
from src.core.disclaimers import GENERAL_DISCLAIMER, NOTES, TAX_DISCLAIMER
from src.rag.retriever import EmbeddingModelUnavailable, IndexNotBuilt
from src.workflow.workflow import build_graph, run_turn


class FakeLLM:
    def __init__(self, *replies, error=None):
        self.replies, self.error, self.calls = list(replies) or ["An ETF holds many investments [1]."], error, []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return AIMessage(content=reply, usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})


def hit(article_id, title, category="ETFs & Mutual Funds", topic="Finance Q&A", section="Overview",
        text="Some text.", score=0.8, rank=1, tax_year=None):
    return {"chunk_id": f"{article_id}#{rank}", "article_id": article_id, "title": title, "topic": topic,
            "category": category, "section": section, "source": "ClariFi Knowledge Base", "references": [],
            "tax_year": tax_year, "text": text, "score": score, "rank": rank}


ETF = hit("what-is-an-etf", "What Is an ETF?", section="The basics", text="An ETF is a basket of investments.")
ETF_2 = hit("what-is-an-etf", "What Is an ETF?", section="Costs", text="ETFs charge an expense ratio.", rank=2)
INDEX = hit("index-funds", "Index Funds Explained", text="An index fund tracks a market index.", rank=3)
BOND = hit("what-is-a-bond", "What Is a Bond?", category="Bonds", text="A bond is a loan.", rank=4)
ROTH = hit("ira-contribution-rules", "IRA Contribution Rules", "Retirement Accounts", "Tax Education",
           text="For 2026 the IRA limit is $7,500.", tax_year=2026)


class FakeSearch:
    """Answers ``retriever.search``: ``answers`` maps (category, topic) to its results."""

    def __init__(self, answers=None, error=None):
        self.answers, self.error, self.calls = answers or {}, error, []

    def __call__(self, query, k=None, category=None, topic=None):
        self.calls.append((query, category, topic))
        if self.error:
            raise self.error
        return list(self.answers.get((category, topic), []))


@pytest.fixture
def search(monkeypatch):
    fake = FakeSearch({("ETFs & Mutual Funds", "Finance Q&A"): [ETF, ETF_2, INDEX], (None, "Finance Q&A"): [ETF, BOND],
                       (None, None): [BOND], (None, "Tax Education"): [ROTH]})
    monkeypatch.setattr(fqa.retriever, "search", fake)
    return fake


@pytest.fixture
def llm(monkeypatch):
    def install(*replies, error=None):
        fake = FakeLLM(*replies, error=error)
        monkeypatch.setattr(fqa, "get_llm", lambda **kw: fake)
        return fake
    return install


def run(query="What is an ETF?", category="ETFs & Mutual Funds", agent=None, **state):
    s = {"user_query": query, "route": {"category": category}, "profile": {"knowledge_level": "beginner"}, **state}
    return (agent or fqa.FinanceQAAgent())(s)["agent_results"][0]


# --------------------------------------------------------------------------- retrieval


def test_searches_the_routes_category_within_its_topic(search, llm):
    llm()
    result = run()
    assert search.calls == [("What is an ETF?", "ETFs & Mutual Funds", "Finance Q&A")]
    assert result["data"]["search_scope"] == "category"


def test_widens_to_the_topic_then_everything_when_nothing_is_found(search, llm):
    llm()
    search.answers.pop(("ETFs & Mutual Funds", "Finance Q&A"))
    assert run()["data"]["search_scope"] == "topic"
    search.answers.pop((None, "Finance Q&A"))
    search.calls.clear()
    assert run()["data"]["search_scope"] == "all"
    assert [c[1:] for c in search.calls] == [("ETFs & Mutual Funds", "Finance Q&A"), (None, "Finance Q&A"), (None, None)]


@pytest.mark.parametrize("category", [None, "Crypto"])
def test_no_or_unknown_category_starts_with_the_topic(search, llm, category):
    llm()
    run(category=category)
    assert search.calls[0][1:] == (None, "Finance Q&A")


def test_a_two_part_question_is_not_held_to_one_category(search, llm):
    llm()
    assert run(query="What's the difference between an ETF and a bond?")["data"]["search_scope"] == "topic"
    assert [c[1:] for c in search.calls] == [(None, "Finance Q&A")]


def test_a_complete_question_from_the_classifier_is_searched_and_answered(search, llm):
    fake = llm()
    run(query="What is an ETF and how is the market?", route={"category": None, "questions": {"finance_qa": "What is an ETF?"}})
    assert search.calls[0][0] == "What is an ETF?" and "User question: What is an ETF?" in fake.calls[0][1].content


def test_nothing_relevant_says_so_and_never_asks_the_llm(monkeypatch, llm):
    monkeypatch.setattr(fqa.retriever, "search", FakeSearch())
    fake = llm()
    result = run()
    assert result["content"] == fqa.NOT_FOUND and fake.calls == [] and result["data"]["answer"] == "none"


def test_an_empty_question_asks_for_one_without_searching(search, llm):
    assert run(query="  ")["content"] == fqa.EMPTY_QUESTION and search.calls == []


@pytest.mark.parametrize("error, message, reason", [
    (IndexNotBuilt("no index"), fqa.KB_NOT_BUILT, "index_not_built"),
    (EmbeddingModelUnavailable("offline"), fqa.KB_MODEL_UNAVAILABLE, "embedding_model_unavailable"),
])
def test_retrieval_that_cannot_run_gets_a_friendly_message(monkeypatch, llm, error, message, reason):
    monkeypatch.setattr(fqa.retriever, "search", FakeSearch(error=error))
    result = run()
    assert result["content"] == message and result["error"] == "kb_unavailable" and result["data"]["reason"] == reason
    assert result["disclaimer"] == GENERAL_DISCLAIMER and "python -m src.rag.ingest" in fqa.KB_NOT_BUILT


# --------------------------------------------------------------------------- the answer


def test_the_llm_gets_numbered_sources_one_per_article_and_the_rules(search, llm):
    fake = llm()
    run()
    system, human = fake.calls[0][0].content, fake.calls[0][1].content
    assert fqa.FINANCE_QA_INSTRUCTIONS in system and "<sources>" in human
    assert "[1] What Is an ETF? (ETFs & Mutual Funds)" in human and "[2] Index Funds Explained" in human
    assert "The basics: An ETF is a basket" in human and "Costs: ETFs charge" in human and "[3]" not in human


def test_citations_follow_the_numbers_cited_renumbered_to_match(search, llm):
    llm("Index funds track an index [2]. ETFs are baskets [1][7].")
    result = run()
    assert result["content"] == "Index funds track an index [1]. ETFs are baskets [2]."
    assert [c["title"] for c in result["citations"]] == ["Index Funds Explained", "What Is an ETF?"]
    assert all(c["kind"] == "kb" and c["url"] is None for c in result["citations"])
    assert result["data"]["sources_supplied"] == 2 and result["data"]["sources_cited"] == 2


def test_an_answer_that_cites_nothing_has_no_sources(search, llm):
    llm("The knowledge base doesn't cover that.")
    assert run()["citations"] == []


def test_links_the_model_writes_are_removed(search, llm):
    llm("See [this page](https://example.com) for more [1]. Also https://bad.example")
    content = run()["content"]
    assert "example.com" not in content and "this page" in content


@pytest.mark.parametrize("error", [LLMUnavailable("no key"),
                                   openai.APIConnectionError(request=httpx.Request("POST", "https://x"))])
def test_without_the_llm_it_shows_the_passages_themselves(search, llm, error):
    llm(error=error)
    result = run()
    assert result["content"].startswith(fqa.EXTRACT_NOTICE) and "**What Is an ETF?** [1]" in result["content"]
    assert "*The basics*" in result["content"] and result["data"]["answer"] == "extract"
    assert [c["title"] for c in result["citations"]] == ["What Is an ETF?", "Index Funds Explained"]


def test_an_empty_llm_reply_falls_back_to_the_passages(search, llm):
    llm("")
    assert run()["data"]["answer"] == "extract"


def test_logs_count_the_work_but_never_hold_the_question(search, llm, capsys):
    llm()
    run(query="What is an ETF secretly?")
    err = capsys.readouterr().err
    assert "finance_qa.retrieve" in err and "secretly" not in err


def test_renumber_citations_keeps_the_order_of_first_use_and_drops_unknown_numbers():
    assert fqa.renumber_citations("B [3]. A [1, 3]. C [9] [3][3].", 3) == ("B [1]. A [2][1]. C [1].", [3, 1])


# --------------------------------------------------------------------------- grounding checks


@pytest.mark.parametrize("answer, support, expected", [
    ("The limit is $7,500 for 2026 [1].", "For 2026 the IRA limit is $7,500.", []),
    ("The limit is $8,000 for 2026 [1].", "For 2026 the IRA limit is $7,500.", ["$8,000"]),
    ("It costs 0.50% a year.", "Fees of 0.5 percent", []),                         # the same value, written differently
    ("About $1.5 million, or $10k.", "between $10,000 and $1,500,000", []),
    ("Expect 10%, yes 10%, or 12 percent.", "a fund", ["10%", "12 percent"]),     # each figure once, as written
    ("There are 3 reasons to wait 5 years [12].", "a fund", []),                   # small counts and citation numbers
    ("A 5% fee or $5.", "a fund", ["5%", "$5"]),                                   # small, but money or a percentage
    ("Withdraw at age 59½, after 30 days.", "from age 59½", ["30"]),
    ("Wait until 59½.", "a fund", ["59½"]),
    ("For example, if you invest $100 at 7%, you'd have $107.", "a fund", []),     # a made-up example isn't a claim
    ("Imagine you own 200 shares. The limit is $8,000.", "a fund", ["$8,000"]),    # but the sentence after it is checked
    ("For example, the 2026 limit is $8,000.", "a fund", ["2026", "$8,000"]),      # a claim, worded as an example
    ("A 401(k), a 529 plan, the S&P 500 and Form 1099-DIV.", "a fund", []),        # names, not figures
    ("A 10-year bond, 2026.", "ends in 2026, after 10 years", []),
    ("", "", []),
])
def test_unsupported_figures_are_those_the_sources_do_not_contain(answer, support, expected):
    assert fqa.unsupported_figures(answer, support) == expected


@pytest.mark.parametrize("answer, expected", [
    ("ClariFi's knowledge base doesn't cover that.", True),
    ("The sources don\u2019t mention crypto lending.", True),
    ("I couldn't find that in the articles.", True),
    ("That isn't covered in ClariFi's articles.", True),
    ("An ETF is a basket of investments.", False),
    ("An ETF doesn't have a fixed price, and bonds do not include voting rights.", False),   # a claim, not a refusal
    ("The knowledge base doesn't cover that. " + "But here is what I know about it. " * 10, False),   # then answers anyway
])
def test_says_not_covered_only_for_a_short_reply_that_says_so(answer, expected):
    assert fqa.says_not_covered(answer) is expected


@pytest.mark.parametrize("reply, uncited, figures", [
    ("An ETF is a basket of investments [1].", False, []),
    ("An ETF is a basket of investments.", True, []),
    ("An ETF is a basket [9].", True, []),                       # the only number cited isn't a source
    ("ETFs return 12% a year [1].", False, ["12%"]),
    ("The knowledge base doesn't cover that.", False, []),
])
@pytest.mark.parametrize("agent", [fqa.FinanceQAAgent, TaxAgent])
def test_both_agents_flag_an_answer_their_sources_do_not_back(search, llm, capsys, agent, reply, uncited, figures):
    llm(reply)
    data = run(category=None, agent=agent())["data"]
    assert (data["uncited"], data["unsupported_figures"]) == (uncited, figures)
    records = [json.loads(line) for line in capsys.readouterr().err.splitlines() if '"grounding_check"' in line]
    assert len(records) == bool(uncited or figures)
    if records:
        assert records[0]["level"] == "WARNING" and records[0]["error"] == "answer_not_grounded"
        assert records[0]["unsupported_figures"] == len(figures) and "12%" not in json.dumps(records)


def test_a_figure_from_the_question_or_the_neighbouring_passages_is_not_flagged(search, llm, monkeypatch):
    def add_context(sources):
        sources[0]["context"] = [{"section": "The basics", "text": "Some ETFs charge 0.03%."}]

    monkeypatch.setattr(fqa.KnowledgeAgent, "_add_context", staticmethod(add_context))
    llm("With $2,000 you could pay 0.03% [1].")
    assert run(query="What would an ETF cost me on $2,000?")["data"]["unsupported_figures"] == []


def test_passages_shown_without_the_llm_are_not_checked(search, llm):
    llm(error=LLMUnavailable("no key"))
    assert not {"uncited", "unsupported_figures"} & set(run()["data"])


@pytest.mark.parametrize("question, agent", [("What is an ETF?", "finance_qa"), ("How does a Roth IRA work?", "tax_qa")])
def test_a_turn_tells_the_user_what_could_not_be_checked(monkeypatch, kb_index, llm, question, agent):
    llm("It pays exactly $98,765 a year.")
    turn = run_turn(build_graph(), question, thread_id=f"grounding-{agent}")
    assert turn["agents"] == [agent] and turn["answer"] == "It pays exactly $98,765 a year."   # the answer isn't changed
    assert turn["disclaimer_notes"][-2:] == [NOTES["uncited"], NOTES["unsupported_figures"].format(figures="$98,765")]


def test_group_sources_keeps_the_best_first_order():
    sources = fqa.group_sources([INDEX, ETF, ETF_2])
    assert [s["article_id"] for s in sources] == ["index-funds", "what-is-an-etf"] and len(sources[1]["passages"]) == 2


# --------------------------------------------------------------------------- follow-ups


def with_history(query, *history, agents=("finance_qa",)):
    messages = [HumanMessage(content=t) if n % 2 == 0 else AIMessage(content=t, response_metadata={"agents": list(agents)})
                for n, t in enumerate(history)]
    return {"messages": messages + [HumanMessage(content=query)]}


def test_a_follow_up_is_rewritten_into_a_standalone_question_before_searching(search, llm):
    fake = llm("How are ETFs taxed?", "ETFs are taxed when sold [1].")
    result = run("How is it taxed?", None, **with_history("How is it taxed?", "What is an ETF?", "An ETF is a basket."))
    assert search.calls[0][0] == "How are ETFs taxed?" and result["data"]["query_rewritten"]
    rewrite = fake.calls[0][1].content
    assert "<conversation>" in rewrite and "User: What is an ETF?" in rewrite and "Latest message: How is it taxed?" in rewrite
    answer = fake.calls[1][1].content
    assert "User question: How is it taxed?" in answer and "How are ETFs taxed?" in answer
    assert result["usage"] == {"input_tokens": 200, "output_tokens": 20}


def test_without_history_the_question_is_searched_as_written(search, llm):
    fake = llm()
    result = run(**with_history("What is an ETF?"))
    assert search.calls[0][0] == "What is an ETF?" and len(fake.calls) == 1 and not result["data"]["query_rewritten"]


def test_query_rewrite_can_be_turned_off(search, llm, monkeypatch):
    off = dataclasses.replace(get_settings(), rag_query_rewrite=False)
    monkeypatch.setattr(fqa, "get_settings", lambda: off)
    fake = llm()
    run("How is it taxed?", None, **with_history("How is it taxed?", "What is an ETF?", "A basket."))
    assert search.calls[0][0] == "How is it taxed?" and len(fake.calls) == 1


def test_without_an_llm_the_follow_up_is_searched_as_written(search, llm):
    llm(error=LLMUnavailable("no key"))
    run("How is it taxed?", None, **with_history("How is it taxed?", "What is an ETF?", "A basket."))
    assert search.calls[0][0] == "How is it taxed?"


def test_conversation_history_keeps_the_last_turns_and_trims_long_answers():
    state = with_history("now?", "q1", "a1", "q2", "x" * 900)
    history = fqa.conversation_history(state, 1)
    assert [m.content[:2] for m in history] == ["q2", "xx"]
    assert fqa.history_block(history).count("x") == 900                                     # the last answer: nearly whole
    older = fqa.conversation_history(with_history("now?", "q1", "x" * 900, "q2", "a2"), 2)
    assert fqa.history_block(older).count("x") == fqa.HISTORY_ANSWER_CHARS


SECOND_POINT = "Explain your second point more simply"
COMPLETE = {"category": None, "questions": {"finance_qa": "Can you explain the second point about ETFs?", "tax_qa": "What about tax?"}}


@pytest.mark.parametrize("agent", [fqa.FinanceQAAgent, TaxAgent])
def test_the_answering_call_sees_the_last_answer_even_when_the_question_is_already_complete(search, llm, agent):
    fake = llm()
    run(SECOND_POINT, agent=agent(), route=COMPLETE,
        **with_history(SECOND_POINT, "What is an ETF?", "1. It holds many stocks [1]. 2. It trades all day, from $25 [2]."))
    system, human = (m.content for m in fake.calls[-1])
    assert "<last_answer>\n1. It holds many stocks . 2. It trades all day, from [amount] .\n</last_answer>" in human
    assert f"The user's exact message: {SECOND_POINT}" in human and fqa.LAST_ANSWER_RULE in system
    assert len(fake.calls) == 1                                                           # no extra call


@pytest.mark.parametrize("rewritten, found", [("How do ETFs trade all day?", True), (SECOND_POINT, False)])
def test_when_nothing_is_found_the_last_answer_fills_in_the_question_and_it_searches_again(monkeypatch, llm, rewritten, found):
    searched = []

    def search(query, k=None, category=None, topic=None):
        searched.append(query)
        return [ETF] if query == "How do ETFs trade all day?" else []

    monkeypatch.setattr(fqa.retriever, "search", search)
    fake = llm(rewritten, "Like a stock, all day [1].")
    verbatim = {"category": None, "questions": {"finance_qa": SECOND_POINT}}                # what the real classifier sent
    said = "1. It holds many stocks. " + "It is a fund. " * 60 + "2. It trades all day."
    result = run(SECOND_POINT, route=verbatim, **with_history(SECOND_POINT, "What is an ETF?", said))
    assert "2. It trades all day." in fake.calls[0][1].content                             # the whole last answer, not its start
    assert (result["data"]["answer"] == "llm") is found and (result["content"] == fqa.NOT_FOUND) is not found
    assert result["data"]["query_rewritten"] is found and len(fake.calls) == 1 + found
    assert searched.count(SECOND_POINT) == 2                                                # its topic, then everything: never repeated


def test_nothing_found_costs_no_call_when_there_is_no_answer_to_refer_to(monkeypatch, llm):
    monkeypatch.setattr(fqa.retriever, "search", FakeSearch())
    fake = llm()
    for history in (with_history(SECOND_POINT), with_history(SECOND_POINT, "How am I doing?", "You hold VTI.", agents=("portfolio",))):
        assert run(SECOND_POINT, route=COMPLETE, **history)["content"] == fqa.NOT_FOUND
    assert fake.calls == []


@pytest.mark.parametrize("agents", [("portfolio",), ("goals",), ("finance_qa", "portfolio"), ("market",), ("news",), ()])
def test_an_answer_that_may_be_about_the_users_money_is_never_passed_on(search, llm, agents):
    fake = llm("How is it taxed?", "An answer [1].")
    history = with_history("How is it taxed?", "How am I doing?", "You hold 40% VTI, worth $9,000.", agents=agents)
    run("How is it taxed?", None, **history)                                              # rewritten first, then answered
    run("How is it taxed?", route=COMPLETE, **history)
    sent = "\n".join(m.content for call in fake.calls for m in call)
    assert len(fake.calls) == 3 and "How am I doing?" in sent
    assert "VTI" not in sent and "9,000" not in sent and "<last_answer>" not in sent and fqa.LAST_ANSWER_RULE not in sent


def test_an_untagged_answer_isnt_passed_on_and_a_long_one_is_shortened():
    state = with_history("now?", "q", "x" * 5000)
    assert len(fqa.last_answer(state)) == fqa.LAST_ANSWER_CHARS and fqa.last_answer(with_history("first?")) == ""
    state["messages"][1] = AIMessage(content="from an older version")
    assert fqa.last_answer(state) == ""


# --------------------------------------------------------------------------- Tax Education


def test_tax_searches_its_own_topic_and_names_the_tax_year(search, llm):
    fake = llm("For 2026 the IRA limit is $7,500 [1].")
    result = run("How much can I put in an IRA?", None, agent=TaxAgent())
    assert search.calls[0][1:] == (None, "Tax Education") and result["disclaimer"] == TAX_DISCLAIMER
    system, human = fake.calls[0][0].content, fake.calls[0][1].content
    assert fqa.TAX_YEAR_RULE in system and "[1] IRA Contribution Rules (Retirement Accounts, tax year 2026)" in human
    assert [c["title"] for c in result["citations"]] == ["IRA Contribution Rules"]


def test_tax_with_nothing_found_points_to_irs_gov_instead_of_a_figure(monkeypatch, llm):
    monkeypatch.setattr(fqa.retriever, "search", FakeSearch())
    fake = llm()
    result = run("What is the 2031 HSA limit?", None, agent=TaxAgent())
    assert result["content"] == fqa.TAX_NOT_FOUND and "IRS.gov" in result["content"] and fake.calls == []
    assert "$" not in result["content"]


def test_tax_without_an_llm_shows_the_passages_with_their_tax_year(search, llm):
    llm(error=LLMUnavailable("no key"))
    content = run("How much can I put in an IRA?", None, agent=TaxAgent())["content"]
    assert "**IRA Contribution Rules** (tax year 2026) [1]" in content


# --------------------------------------------------------------------------- through the graph


def test_a_turn_cites_a_real_article_from_the_knowledge_base(monkeypatch, kb_index):
    fake = FakeLLM("An ETF is a fund that trades on an exchange [1].")
    monkeypatch.setattr(fqa, "get_llm", lambda **kw: fake)
    turn = run_turn(build_graph(), "What is an ETF?", thread_id="fqa-real-1")
    titles = {c["title"] for c in json.loads((kb_index / "chunks.json").read_text("utf-8"))["chunks"]}
    assert turn["agents"] == ["finance_qa"] and turn["disclaimer"] == GENERAL_DISCLAIMER
    assert len(turn["citations"]) == 1 and turn["citations"][0]["title"] in titles
    assert turn["answer"].startswith("An ETF is a fund that trades on an exchange [1].")


def test_a_keyless_turn_answers_from_the_passages():
    turn = run_turn(build_graph(), "What is a bond and how does it pay interest?", thread_id="fqa-real-2")
    result = turn["results"][0]
    assert turn["agents"] == ["finance_qa"] and result["data"]["answer"] == "extract"
    assert turn["citations"] and all(c["kind"] == "kb" for c in turn["citations"])


def test_a_keyless_tax_turn_answers_from_the_tax_articles():
    turn = run_turn(build_graph(), "How does a Roth IRA work?", thread_id="tax-real-1")
    result = turn["results"][0]
    assert turn["agents"] == ["tax_qa"] and result["data"]["answer"] == "extract"
    assert result["data"]["passages"][0]["topic"] == "Tax Education" and turn["disclaimer"] == TAX_DISCLAIMER


# --------------------------------------------------------------------------- live: the real model and index


@pytest.mark.live
def test_live_what_is_an_etf_cites_a_real_article():
    turn = run_turn(build_graph(), "What is an ETF?", thread_id="fqa-live-1")
    assert turn["agents"] == ["finance_qa"] and turn["citations"]
    assert any("ETF" in c["title"] for c in turn["citations"])
