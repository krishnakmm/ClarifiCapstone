"""The MCP server (src/mcp_server/server.py).

The tools are plain functions, so most tests call them directly: offline, over the shared test index of the
committed knowledge base (fake embedder, ``tests/conftest.py``) and sample quotes (mock mode). The last section
goes through the MCP SDK's in-memory client, and skips when the ``mcp`` package isn't installed.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from src.core.disclaimers import GENERAL_DISCLAIMER, MARKET_DISCLAIMER, TAX_DISCLAIMER
from src.mcp_server import server as mcp
from src.mcp_server.server import ToolProblem
from src.rag.retriever import IndexNotBuilt

HOLDINGS = [
    {"ticker": "VTI", "quantity": 10, "price": 320, "asset_class": "us_equity", "asset_type": "fund",
     "expense_ratio_pct": 0.03},
    {"ticker": "BND", "quantity": 20, "price": 74, "asset_class": "bond", "asset_type": "fund"},
]


# --------------------------------------------------------------------------- the tools as functions


def test_search_returns_passages_with_citations_and_the_disclaimer():
    out = mcp.search_knowledge_base("What is an ETF exchange traded fund?")
    assert out["count"] == len(out["results"]) > 0 and out["note"] is None
    first = out["results"][0]
    assert first["citation"]["kind"] == "kb" and first["citation"]["source"] == "ClariFi Knowledge Base"
    assert first["article_id"] and first["text"] and out["disclaimer"] == GENERAL_DISCLAIMER


def test_search_of_the_tax_topic_carries_the_tax_disclaimer():
    out = mcp.search_knowledge_base("Roth IRA contribution", topic="Tax Education")
    assert out["count"] and out["disclaimer"] == TAX_DISCLAIMER


def test_search_with_nothing_relevant_says_not_to_guess():
    out = mcp.search_knowledge_base("what is the")   # only stop words: the stand-in embedder matches nothing
    assert out["count"] == 0 and "don't guess" in out["note"]


@pytest.mark.parametrize("args, problem", [({"category": "Crypto"}, "unknown category"),
                                           ({"topic": "Cooking"}, "unknown topic")])
def test_search_rejects_an_unknown_category_or_topic(args, problem):
    with pytest.raises(ToolProblem, match=problem):
        mcp.search_knowledge_base("bonds", **args)


def test_search_without_an_index_names_the_ingest_command(monkeypatch):
    def broken(*a, **k):
        raise IndexNotBuilt("no index")

    monkeypatch.setattr(mcp.retriever, "search", broken)
    with pytest.raises(ToolProblem, match="python -m src.rag.ingest"):
        mcp.search_knowledge_base("bonds")


def test_get_article_returns_the_whole_article_with_its_references():
    out = mcp.get_article("roth-vs-traditional-ira")
    assert out["title"] == "Roth vs. Traditional IRA" and out["topic"] == "Tax Education" and out["body"]
    assert out["references"][0]["url"].startswith("https://") and out["disclaimer"] == TAX_DISCLAIMER
    with pytest.raises(ToolProblem, match="no article"):
        mcp.get_article("no-such-article")


def test_get_glossary_term_matches_case_and_a_short_form():
    assert mcp.get_glossary_term("expense ratio")["term"] == "Expense ratio"
    out = mcp.get_glossary_term("health savings account")
    assert out["term"] == "Health savings account (HSA)" and out["topic"] == "Tax Education"
    assert out["articles"] == [{"id": "health-savings-accounts", "title": "Health Savings Accounts (HSAs)"}]
    with pytest.raises(ToolProblem, match="no glossary term"):
        mcp.get_glossary_term("flux capacitor")


def test_list_categories_counts_articles_and_glossary_terms():
    rows = {r["name"]: r for r in mcp.list_categories()["categories"]}
    assert sum(r["articles"] for r in rows.values()) == 108 and sum(r["glossary_terms"] for r in rows.values()) == 165
    assert all(r["glossary_terms"] > 0 for r in rows.values())   # every category has terms
    assert rows["Investment Taxes"]["topic"] == "Tax Education" and rows["Stocks"]["topic"] == "Finance Q&A"


def test_get_quote_comes_with_its_source_and_the_market_disclaimer():
    out = mcp.get_quote("AAPL")
    assert out["symbol"] == "AAPL" and out["price"] > 0 and out["source"] and out["disclaimer"] == MARKET_DISCLAIMER
    with pytest.raises(ToolProblem, match="isn't a valid ticker"):
        mcp.get_quote("not a ticker!")


def test_analyze_portfolio_explains_and_never_recommends():
    out = mcp.analyze_portfolio([mcp.Holding(**h) for h in HOLDINGS], name="Two funds")
    assert out["analysis"]["total_value"] == pytest.approx(10 * 320 + 20 * 74)
    assert "Two funds" in out["summary"] and out["disclaimer"] == GENERAL_DISCLAIMER


def test_analyze_portfolio_reports_bad_holdings():
    with pytest.raises(ToolProblem, match="the holdings have problems"):
        mcp.analyze_portfolio([{**HOLDINGS[0], "asset_type": "spaceship"}])


def test_tool_calls_log_the_tool_and_never_the_question(capsys):
    mcp.search_knowledge_base("my secret question about bonds")
    with pytest.raises(ToolProblem):
        mcp.get_article("nope")
    err = capsys.readouterr().err
    records = [json.loads(line) for line in err.splitlines() if '"mcp_tool_called"' in line]
    assert [(r["tool"], r["ok"]) for r in records] == [("search_knowledge_base", True), ("get_article", False)]
    assert "secret question" not in err


def test_every_tool_has_a_description_and_the_names_match():
    assert tuple(t.__name__ for t in mcp.TOOLS) == mcp.TOOL_NAMES and all(t.__doc__ for t in mcp.TOOLS)


# --------------------------------------------------------------------------- through the MCP protocol


def _call(server, tool, **args):
    from mcp import Client

    async def go():
        async with Client(server) as client:
            return await client.call_tool(tool, args)
    return asyncio.run(go())


def test_the_server_lists_its_six_tools_with_descriptions():
    pytest.importorskip("mcp")
    from mcp import Client

    async def go():
        async with Client(mcp.build_server()) as client:
            return (await client.list_tools()).tools
    tools = asyncio.run(go())
    assert {t.name for t in tools} == set(mcp.TOOL_NAMES) and all(t.description for t in tools)


def test_a_tool_call_and_a_tool_error_go_through_the_protocol():
    pytest.importorskip("mcp")
    server = mcp.build_server()
    ok = _call(server, "get_glossary_term", term="expense ratio")
    assert not ok.is_error
    bad = _call(server, "get_article", article_id="no-such-article")
    assert bad.is_error and "no article" in bad.content[0].text
