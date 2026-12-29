"""ClariFi's MCP server: its tools for AI assistants such as Claude Desktop.

Run it with ``python -m src.mcp_server.server`` (stdio). It is a second, narrower front door onto the same tool layer the
agents use, and skips the router:

* ``search_knowledge_base``: the retriever's best passages, each with its citation.
* ``get_article``, ``get_glossary_term``, ``list_categories``: the curated content (``src/rag/articles.py``).
* ``get_quote``: :func:`src.data.market_api.get_quote`, through the cache and fallbacks, with freshness.
* ``analyze_portfolio``: the Portfolio agent's checks and analysis (:mod:`src.agents.portfolio`).

No finance logic lives here: each tool calls the existing function. The tools are plain functions, so they
are tested without the MCP SDK; :func:`build_server` registers them, and a :class:`ToolProblem` reaches the
assistant as an error result with its message. Every response carries the educational disclaimer, plus citations or freshness. Over stdio
only protocol messages go to stdout; ClariFi's logs already go to stderr (and ``logs/clarifi.jsonl``). Tool
calls log the tool name, outcome and time, never the question, symbol or holdings.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from functools import lru_cache, wraps
from typing import Annotated, Any

from pydantic import BaseModel, Field

from src.agents import portfolio as pf
from src.agents.market import source_label
from src.core.config import get_settings
from src.core.disclaimers import GENERAL_DISCLAIMER, MARKET_DISCLAIMER, TAX_DISCLAIMER
from src.core.logger import log_event
from src.data import market_api
from src.rag import retriever
from src.rag.articles import TOPICS, Article, GlossaryTerm, load_articles, load_glossary
from src.rag.retriever import INGEST_COMMAND, EmbeddingModelUnavailable, IndexNotBuilt, to_citation

INSTRUCTIONS = """\
ClariFi is a financial-literacy coach for beginner investors. Its tools give education, not advice:
answer from what they return, cite the knowledge-base sources they name, and pass on their disclaimer.
Never tell the user to buy, sell or hold anything."""

TOOL_NAMES = ("search_knowledge_base", "get_article", "get_glossary_term", "list_categories", "get_quote",
              "analyze_portfolio")


class ToolProblem(ValueError):
    """A tool call that can't be answered; the message is safe to show the assistant."""


class Holding(BaseModel):
    """One holding, with the same fields as a ClariFi portfolio CSV."""

    ticker: str = Field(description="Ticker symbol, e.g. VTI")
    quantity: float = Field(description="Number of shares or units, above 0")
    price: float = Field(description="Price per share or unit in US dollars")
    asset_class: str = Field(description="One of: " + ", ".join(pf.ASSET_CLASS_LABELS))
    asset_type: str = Field(description="One of: " + ", ".join(pf.ASSET_TYPE_LABELS))
    sector: str | None = Field(default=None, description="Sector of an individual stock, e.g. Technology")
    name: str | None = Field(default=None, description="Name of the investment")
    expense_ratio_pct: float | None = Field(default=None, description="A fund's yearly fee in percent, e.g. 0.03")


@contextmanager
def _timed(tool: str):
    """Log the tool call: name, outcome and time only."""
    started = time.perf_counter()
    error = None
    try:
        yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        log_event("mcp_tool_called", tool=tool, ok=error is None, error=error,
                  latency_ms=int((time.perf_counter() - started) * 1000))


@lru_cache(maxsize=1)
def _content(categories: tuple[str, ...]) -> tuple[tuple[Article, ...], tuple[GlossaryTerm, ...]]:
    """The articles and glossary, read once per server run."""
    articles, _ = load_articles(categories)
    terms, _, _ = load_glossary(categories, articles={a.id: a.category for a in articles})
    return tuple(articles), tuple(terms)


def _check(category: str | None, topic: str | None) -> None:
    categories = get_settings().kb_categories
    if category is not None and category not in categories:
        raise ToolProblem(f"unknown category {category!r}; expected one of {', '.join(categories)}")
    if topic is not None and topic not in TOPICS.values():
        raise ToolProblem(f"unknown topic {topic!r}; expected one of {', '.join(TOPICS.values())}")


# --------------------------------------------------------------------------- the tools


def search_knowledge_base(
    query: Annotated[str, Field(description="A question or words to look for", min_length=1)],
    k: Annotated[int, Field(description="How many passages at most", ge=1, le=20)] = 4,
    category: Annotated[str | None, Field(description="Only this category (see list_categories)")] = None,
    topic: Annotated[str | None, Field(description="Only this topic: 'Finance Q&A' or 'Tax Education'")] = None,
) -> dict[str, Any]:
    """Search ClariFi's curated financial-literacy articles and glossary. Returns the most relevant passages,
    each with the article it comes from, to cite in your answer."""
    with _timed("search_knowledge_base"):
        _check(category, topic)
        try:
            results = retriever.search(query, k=k, category=category, topic=topic)
        except IndexNotBuilt:
            raise ToolProblem(f"ClariFi's knowledge base isn't built on this computer; run `{INGEST_COMMAND}`.") from None
        except EmbeddingModelUnavailable:
            raise ToolProblem("ClariFi's search model isn't available; it downloads once from Hugging Face, so "
                              "check the internet connection.") from None
        tax = any(r.get("topic") == TOPICS["tax-education"] for r in results)
        return {
            "count": len(results),
            "results": [{"text": r["text"], "section": r.get("section"), "score": r["score"],
                         "article_id": r["article_id"], "tax_year": r.get("tax_year"), "citation": to_citation(r)}
                        for r in results],
            "note": None if results else "Nothing in ClariFi's knowledge base matches; don't guess.",
            "disclaimer": TAX_DISCLAIMER if tax else GENERAL_DISCLAIMER,
        }


def get_article(article_id: Annotated[str, Field(description="The article's id, from a search result")]) -> dict[str, Any]:
    """One whole knowledge-base article, by id."""
    with _timed("get_article"):
        articles, _ = _content(get_settings().kb_categories)
        a = next((a for a in articles if a.id == article_id), None)
        if a is None:
            raise ToolProblem(f"no article with id {article_id!r}; search_knowledge_base returns article ids")
        return {
            "id": a.id, "title": a.title, "topic": a.topic, "category": a.category, "subcategory": a.subcategory,
            "summary": a.summary, "body": a.body, "tax_year": a.tax_year, "last_reviewed": a.last_reviewed.isoformat(),
            "references": [{"title": r.title, "publisher": r.publisher, "url": r.url} for r in a.references],
            "source": "ClariFi Knowledge Base",
            "disclaimer": TAX_DISCLAIMER if a.topic == TOPICS["tax-education"] else GENERAL_DISCLAIMER,
        }


def get_glossary_term(term: Annotated[str, Field(description="A term, e.g. 'expense ratio'", min_length=1)]) -> dict[str, Any]:
    """A plain-language definition from ClariFi's glossary."""
    with _timed("get_glossary_term"):
        articles, terms = _content(get_settings().kb_categories)
        wanted = term.strip().lower()
        found = next((t for t in terms if t.term.lower() == wanted), None) or next(
            (t for t in terms if t.term.lower().split(" (")[0] == wanted), None)
        if found is None:
            raise ToolProblem(f"no glossary term {term!r}; try search_knowledge_base")
        titles = {a.id: a.title for a in articles}
        return {"term": found.term, "definition": found.definition, "category": found.category,
                "topic": found.topic, "related": list(found.related),
                "articles": [{"id": i, "title": titles[i]} for i in found.articles if i in titles],
                "source": "ClariFi Knowledge Base",
                "disclaimer": GENERAL_DISCLAIMER}


def list_categories() -> dict[str, Any]:
    """The knowledge base's categories, with their topic and how many articles and glossary terms each has."""
    with _timed("list_categories"):
        categories = get_settings().kb_categories
        articles, terms = _content(categories)
        rows = []
        for c in categories:
            in_category = [a for a in articles if a.category == c]
            rows.append({"name": c, "topic": in_category[0].topic if in_category else None,
                         "articles": len(in_category), "glossary_terms": sum(t.category == c for t in terms)})
        return {"categories": rows, "disclaimer": GENERAL_DISCLAIMER}


def get_quote(symbol: Annotated[str, Field(description="A ticker symbol, e.g. AAPL or VTI")]) -> dict[str, Any]:
    """The latest quote ClariFi can get for a symbol (cached up to 30 minutes; sample data when live data is
    unavailable), with where it came from and how fresh it is."""
    with _timed("get_quote"):
        try:
            quote = market_api.get_quote(symbol)
        except market_api.InvalidSymbol:
            raise ToolProblem(f"{symbol!r} isn't a valid ticker symbol") from None
        except market_api.SymbolNotFound:
            raise ToolProblem(f"no quote found for {symbol!r}; check the symbol") from None
        except market_api.QuoteUnavailable:
            raise ToolProblem(f"no quote for {symbol!r} is available right now; try again later") from None
        return {**quote, "source": source_label(quote), "disclaimer": MARKET_DISCLAIMER}


def analyze_portfolio(
    holdings: Annotated[list[Holding], Field(description="The portfolio's holdings", min_length=1)],
    name: Annotated[str, Field(description="A name for the portfolio")] = "Your portfolio",
) -> dict[str, Any]:
    """Explain a portfolio's diversification, risk profile, fees and sector mix, in plain language. Describes
    the portfolio; never recommends trades."""
    with _timed("analyze_portfolio"):
        rows = [h.model_dump(exclude_none=True) if isinstance(h, BaseModel) else dict(h) for h in holdings]
        try:
            checked = pf.check_holdings(rows)
            portfolio = pf.make_portfolio(checked, name[:pf.MAX_NAME_CHARS], "mcp")
            analysis = pf.analyze_portfolio(portfolio, get_settings())
        except pf.PortfolioError as exc:
            raise ToolProblem("the holdings have problems: " + "; ".join(str(p) for p in exc.problems)) from None
        except ValueError as exc:
            raise ToolProblem(f"the portfolio can't be analyzed: {exc}") from None
        return {"summary": pf.format_analysis(portfolio, analysis), "analysis": analysis,
                "disclaimer": GENERAL_DISCLAIMER}


TOOLS = (search_knowledge_base, get_article, get_glossary_term, list_categories, get_quote, analyze_portfolio)


# --------------------------------------------------------------------------- the server


def build_server():
    """The MCP server with every tool registered. Needs the ``mcp`` package (requirements.txt). A tool that
    raises :class:`ToolProblem` comes back to the assistant as an error result carrying its message."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("ClariFi", instructions=INSTRUCTIONS)
    for tool in TOOLS:
        server.tool()(_reporting_problems(tool))
    return server


def _reporting_problems(tool):
    """``tool``, with a :class:`ToolProblem` raised as the SDK's ``ToolError``. The SDK passes only a
    ``ToolError``'s message to the assistant; any other exception is hidden as a crash. ``wraps`` keeps the
    name, docstring and signature the SDK builds the tool's schema from."""
    from mcp.server.mcpserver.exceptions import ToolError

    @wraps(tool)
    def run(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except ToolProblem as exc:
            raise ToolError(str(exc)) from None

    return run


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
