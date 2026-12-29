"""Market Analysis specialist agent.

Looks up quotes and price trends for up to ``market.max_tickers`` symbols through
``src.data.market_api`` and explains what they mean for a beginner. The figures always come from code; the LLM only explains them
and never predicts. Without an LLM the agent still answers with the figures and a short notice.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.core.base_agent import BaseAgent, education_rules, get_llm, has_only_known_numbers, llm_errors, question_for
from src.core.config import get_settings
from src.core.disclaimers import MARKET_DISCLAIMER
from src.core.logger import log_event
from src.core.state import AgentState, Freshness, ToolCall
from src.data import market_api
from src.data.market_api import (Fundamentals, FundamentalsUnavailable, History, HistoryUnavailable, InvalidSymbol, Quote,
                                 QuoteUnavailable, SymbolNotFound)
from src.utils.calculators import price_trend

ASK_FOR_TICKER = (
    "Which stock or ETF would you like me to look up? Give me its ticker symbol, for example "
    "`AAPL` for Apple or `VTI` for a total-market ETF."
)

# Broad funds that stand in for "the market" when a question names no ticker, and what each one follows.
OVERVIEW_FUNDS: dict[str, str] = {
    "SPY": "500 large U.S. companies (the S&P 500)",
    "QQQ": "100 large Nasdaq companies, many in technology",
    "BND": "the broad U.S. bond market",
}
# The Markets tab adds two more. Chat keeps to three, as each of its quotes can use an Alpha Vantage call.
MARKETS_TAB_FUNDS: dict[str, str] = {
    **OVERVIEW_FUNDS,
    "VXUS": "companies outside the U.S., in richer and developing countries",
    "IWM": "about 2,000 smaller U.S. companies (the Russell 2000)",
}
OVERVIEW_INTRO = "**The market at a glance.** No single number is \"the market\", so here are three broad funds:"
_OVERVIEW_RE = re.compile(
    r"\bmarkets? overview\b|\bhow(?:'s|'re| is| are| did| has| have)? (?:the )?(?:stock |u\.?s\.? |bond )*markets?\b"
    r"(?! (?:cap|order|maker|price|value))|\bmarket trends?\b", re.I)

LLM_NOTICE = "_I couldn't reach the language model, so this is a short explanation without it._"
UNGROUNDED_NOTICE = "_The language model's explanation used a figure that isn't in this data, so this is a standard one._"
# Numbers that aren't figures about the stock: index names, "52-week", "12 months", and the $1 in "for each $1 of profit".
_NOT_FIGURES_RE = re.compile(r"\b(?:S&P|Nasdaq|Russell|Dow)[ -]\d+\b|\b52[- ]weeks?\b|\b12[- ]months?\b|\$1(?!\d|[.,]\d)", re.I)

NO_LLM_EXPLANATION = (
    "The day change compares the latest price with the previous trading day's close. A single "
    "day's move often reflects news or the overall market mood, and says little about a company's "
    "long-term value. ClariFi explains moves like this; it doesn't predict where prices go next."
)

NO_LLM_TREND = (
    "A trend shows where the price has been, not where it's going: prices that rose over the past months can "
    "fall in the next ones."
)

MARKET_INSTRUCTIONS = """\
Your task: explain the stock or ETF quotes below to the user, answering their question.
- The quotes inside <quote_data> come from ClariFi's market-data tools. Use only those figures, \
and don't restate them in a table: the user already sees them above your answer.
- Explain what the day's change means in plain terms: it compares the price with the previous trading day's close, \
not with the start of the same day. Never predict future prices.
- Name the trading day instead of saying "today", because the prices may be from an earlier day.
- When a trend is given, explain what it shows about the past, including the ups and downs on the way, and say \
that a past trend doesn't tell where the price goes next. Give no reason for it.
- If the user asks whether to buy, sell, or hold, don't answer that: explain what a beginner could \
consider instead (time horizon, diversification, how a single stock differs from a fund).
- If a quote is marked cached, fallback, or sample, say briefly that it may not be current.
- Keep it under 150 words."""

OVERVIEW_INSTRUCTIONS = """\
The user asked about the market as a whole, and these funds stand in for it.
- Say what moved and by how much. The data has no reasons, so give none: no "suggests", "sentiment", \
"investors are" or "because of".
- End by saying that one day's move says little about the long term."""

FUNDAMENTALS_INSTRUCTIONS = """\
Key figures are given too (sector or fund category, P/E, dividend yield, 52-week range).
- Explain what each figure the user asked about means, using its number: P/E is the price divided by a year of \
earnings per share; dividend yield is a year of dividends as a share of the price; the 52-week range is the lowest \
and highest price in the past year.
- A P/E or a yield is neither good nor bad on its own: say what a higher or lower one can reflect, and that it \
compares best with similar companies. Never call a stock cheap, expensive, undervalued or a bargain.
- A figure marked not available is unknown: say so, and never treat it as zero."""

# One line each for the Markets tab and Chat. Keys are Fundamentals fields.
FUNDAMENTAL_LABELS: dict[str, str] = {
    "sector": "Sector", "category": "Fund category", "pe_ratio": "P/E ratio",
    "dividend_yield_pct": "Dividend yield", "week52": "52-week range",
}
FUNDAMENTAL_EXPLANATIONS: dict[str, str] = {
    "sector": "The part of the economy the company works in. Companies in one sector often move together.",
    "category": "The kind of investments the fund holds, so it can be compared with similar funds.",
    "pe_ratio": ("The price divided by a year of earnings per share: what investors pay for each dollar of profit. "
                 "Compare it with similar companies; on its own it isn't good or bad."),
    "dividend_yield_pct": "A year of dividends as a share of the price. Dividends can be cut, and the price can still fall.",
    "week52": "The lowest and highest price over the past year. It shows how far the price has swung, not where it goes next.",
}
FUNDAMENTALS_RE = re.compile(
    r"\bp\s*/\s*e\b|\bpe ratio\b|price[- ]to[- ]earnings|\bdividends?\b|\byields?\b|\b52[- ]?weeks?\b|\bfundamentals?\b"
    r"|\bvaluation\b|\bsector\b|\bkey (?:figures|numbers|stats)\b", re.I)
NOT_AVAILABLE = "not available"


def fundamental_values(f: Fundamentals) -> dict[str, str]:
    """Each figure as text, keyed like ``FUNDAMENTAL_LABELS``: a company gets a sector and a fund a category.
    Unknown figures read "not available", never zero."""
    kind = "category" if f["category"] and not f["sector"] else "sector"
    pe, dy = f["pe_ratio"], f["dividend_yield_pct"]
    low, high = f["week52_low"], f["week52_high"]
    return {
        kind: f[kind] or NOT_AVAILABLE,   # type: ignore[literal-required]
        "pe_ratio": NOT_AVAILABLE if pe is None else f"{pe:,.1f}",
        "dividend_yield_pct": NOT_AVAILABLE if dy is None else ("none paid" if dy == 0 else f"{dy:.2f}%"),
        "week52": NOT_AVAILABLE if low is None or high is None else f"${low:,.2f} to ${high:,.2f}",
    }


def range_position(price: float, low: float | None, high: float | None) -> float | None:
    """Where a price sits in its 52-week range: 0 at the low, 100 at the high; None without a range."""
    if low is None or high is None or high <= low:
        return None
    return max(0.0, min(100.0, (price - low) / (high - low) * 100))


def fundamentals_line(f: Fundamentals, price: float | None = None) -> str:
    """One markdown line with the key figures, all from code."""
    values = fundamental_values(f)
    text = " · ".join(f"{FUNDAMENTAL_LABELS[k].lower() if k != 'pe_ratio' else 'P/E'} {v}" for k, v in values.items())
    where = range_position(price, f["week52_low"], f["week52_high"]) if price is not None else None
    if where is not None:
        text += f" (the price is {where:.0f}% of the way from the low to the high)"
    if f["range_from_closes"] and values["week52"] != NOT_AVAILABLE:
        text += "; the range uses daily closing prices"
    return f"Key figures for **{f['symbol']}**: {text}."


DEFAULT_TREND: tuple[int, str] = (183, "6 months")
MAX_TREND_DAYS = 365   # the client keeps a year of daily closes
_COUNT = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "nine": 9, "ten": 10, "twelve": 12}
_UNIT_DAYS = {"week": 7, "month": 30.5, "year": 365}
_PERIOD_RE = re.compile(
    rf"\b(?:(?P<n>\d{{1,3}}|{'|'.join(_COUNT)})[\s-]|(?:past|last|previous)\s)(?P<unit>week|month|year)s?\b", re.I)


def trend_period(query: str) -> tuple[int, str, bool]:
    """(days, label, whether more than a year was asked for) for the trend a question is about: the period
    it names, or the last six months."""
    match = _PERIOD_RE.search(query)
    raw = (match.group("n") or "1").lower() if match else "0"
    n = _COUNT.get(raw) or int(raw)
    if not match or not n:
        return (*DEFAULT_TREND, False)
    unit = match.group("unit").lower()
    days = round(n * _UNIT_DAYS[unit])
    if days > MAX_TREND_DAYS + 1:   # 12 months comes to 366
        return MAX_TREND_DAYS, "1 year", True
    return min(days, MAX_TREND_DAYS), f"{n} {unit}{'' if n == 1 else 's'}", False


def describe_trend(trend: dict, label: str) -> str:
    """The trend in two sentences, with every figure from code."""
    over = f"the last {label}" if trend["covers_span"] else f"the period since {trend['start_day']}, the earliest price found"
    moved = ("about flat" if trend["direction"] == "flat" else trend["direction"]) + f" ({trend['change_pct']:+.1f}%)"
    return (f"Trend over {over}: **{moved}**, from ${trend['start']:,.2f} to ${trend['end']:,.2f}. Closing prices ranged "
            f"from ${trend['low']:,.2f} to ${trend['high']:,.2f}, and the largest drop from a high was {trend['largest_drop_pct']:.1f}%.")


_FRESHNESS_RANK = {"live": 0, "cached": 1, "fallback": 2}


def _when(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return iso


def source_label(quote: Quote, when: Callable[[str | None], str] | None = None) -> str:
    """Plain-words label for where a quote came from, shown next to its figures. ``when`` formats
    the fetch time; by default UTC (the UI passes a local-time formatter)."""
    when = when or _when
    fresh = quote["freshness"]
    if fresh["provider"] == "sample_data":
        return "sample data: illustrative figures, not a real quote"
    if fresh["provider"] == "snapshot":
        return f"offline snapshot: the real close on {quote['trading_day']}, not live"
    provider = "Alpha Vantage" if fresh["provider"] == "alpha_vantage" else "yfinance"
    if fresh["status"] == "live":
        return f"live from {provider}"
    if fresh["status"] == "cached":
        return f"cached, fetched from {provider} {when(quote['fetched_at'])}"
    return f"fallback: providers unavailable, last fetched from {provider} {when(quote['fetched_at'])}"


def history_label(history: History, when: Callable[[str | None], str] | None = None) -> str:
    """Plain-words label for where past prices came from, like ``source_label``."""
    fresh = history["freshness"]
    if fresh["provider"] == "snapshot":
        return f"offline snapshot: real closes up to {fresh['as_of']}, not live"
    return source_label(history, when)   # type: ignore[arg-type]


def quote_line(quote: Quote) -> str:
    """One markdown line with the figures, all from code."""
    volume = f" · volume {quote['volume']:,}" if quote.get("volume") is not None else ""
    return (
        f"**{quote['symbol']}**: ${quote['price']:,.2f}, {quote['change']:+,.2f} "
        f"({quote['change_pct']:+.2f}%) on {quote['trading_day']}{volume} · *{source_label(quote)}*"
    )


def quote_block(quote: Quote, trend: dict | None, label: str, figures: Fundamentals | None, overview: bool) -> str:
    """A quote's line, then what it follows (in an overview), its trend and its key figures, when there are any."""
    lines = [quote_line(quote)]
    if overview:
        lines.append(f"Follows {OVERVIEW_FUNDS[quote['symbol']]}.")
    if trend:
        lines.append(describe_trend(trend, label))
    if figures:
        lines.append(fundamentals_line(figures, quote["price"]))
    return "  \n".join(lines)


def _check_symbols(requested: list) -> tuple[list[str], list[str]]:
    """(the tickers to look up, without repeats; those that aren't tickers)."""
    symbols: list[str] = []
    invalid: list[str] = []
    for raw in requested:
        try:
            symbols.append(market_api.normalize_symbol(raw))
        except InvalidSymbol:
            invalid.append(str(raw))
    return list(dict.fromkeys(symbols)), invalid


def _fetch(name: str, sym: str, tools: list[ToolCall]) -> Any:
    """Call ``market_api``'s function ``name`` for a ticker and record it in ``tools``, also when it raises."""
    start = time.perf_counter()
    try:
        found = getattr(market_api, name)(sym)
    except (SymbolNotFound, QuoteUnavailable, HistoryUnavailable, FundamentalsUnavailable):
        tools.append(_tool(False, "n/a", start, name))
        raise
    tools.append(_tool(True, found["cache_status"], start, name))
    return found


def _fetch_trends(quotes: list[Quote], span: Any, label: str, tools: list[ToolCall]) -> dict[str, dict]:
    """Each quote's price trend. One without past prices is left out: the quote still answers."""
    trends: dict[str, dict] = {}
    for sym in (q["symbol"] for q in quotes):
        try:
            history = _fetch("get_history", sym, tools)
        except HistoryUnavailable:
            continue
        trend = price_trend(history["days"], history["closes"], span)
        if trend:
            trends[sym] = {**trend, "label": label, "source": history_label(history)}
    return trends


def _fetch_fundamentals(quotes: list[Quote], tools: list[ToolCall]) -> dict[str, Fundamentals]:
    """Each quote's key figures, for those that have them."""
    fundamentals: dict[str, Fundamentals] = {}
    for sym in (q["symbol"] for q in quotes):
        try:
            fundamentals[sym] = _fetch("get_fundamentals", sym, tools)
        except FundamentalsUnavailable:
            continue
    return fundamentals


def _coverage_notes(trends: dict[str, dict], too_long: bool, no_figures: bool) -> list[str]:
    """What the figures are based on, and what couldn't be shown."""
    notes = ["Key figures such as the P/E and dividend yield aren't available for these right now."] if no_figures else []
    if not trends:
        return [*notes, "Past prices aren't available right now, so there's no trend to show."]
    sources = "; ".join(sorted({t["source"] for t in trends.values()}))
    notes.append(f"*Trends use daily closing prices, without dividends ({sources}). The **Markets** tab has a chart.*")
    if too_long:
        notes.append("ClariFi has one year of daily prices, so that's the longest trend it can show.")
    return notes


class MarketAgent(BaseAgent):
    """Explains stock and ETF quotes and what a day's move means; never predicts or advises."""

    name = "market"
    disclaimer = MARKET_DISCLAIMER

    def handle(self, state: AgentState) -> dict:
        route = state.get("route") or {}
        question = question_for(state, "market")
        # A question about the market as a whole isn't about the last ticker discussed.
        overview = not route.get("tickers") and bool(_OVERVIEW_RE.search(question.replace("\u2019", "'")))
        requested = list(OVERVIEW_FUNDS) if overview else list(route.get("tickers") or state.get("last_tickers") or [])
        if not requested:
            return {
                "content": ASK_FOR_TICKER,
                "needs_input": True,
                "state_updates": {"pending_agent": "market"},
            }

        symbols, invalid = _check_symbols(requested)
        max_tickers = get_settings().market_max_tickers
        symbols, skipped = symbols[:max_tickers], symbols[max_tickers:]

        quotes: list[Quote] = []
        not_found: list[str] = []
        unavailable: list[str] = []
        tools: list[ToolCall] = []
        for sym in symbols:
            try:
                quotes.append(_fetch("get_quote", sym, tools))
            except SymbolNotFound:
                not_found.append(sym)
            except QuoteUnavailable:
                unavailable.append(sym)

        span, label, too_long = trend_period(question)
        trends = _fetch_trends(quotes, span, label, tools)
        wants_figures = not overview and bool(FUNDAMENTALS_RE.search(question))
        fundamentals = _fetch_fundamentals(quotes, tools) if wants_figures else {}

        explanation, usage, notice = "", {"input_tokens": 0, "output_tokens": 0}, ""
        if quotes:
            explanation, usage, notice = self._explain(state, quotes, trends, overview, fundamentals)

        parts = [quote_block(q, trends.get(q["symbol"]), label, fundamentals.get(q["symbol"]), overview) for q in quotes]
        if quotes:
            if overview:
                parts.insert(0, OVERVIEW_INTRO)
            parts += _coverage_notes(trends, too_long, no_figures=wants_figures and not fundamentals)
        if explanation:
            parts.append(explanation)
        notes = _notes(invalid, not_found, unavailable, skipped)
        if notes:
            parts.append(notes)
        if notice:
            parts.append(notice)

        freshness: Freshness | None = None
        if quotes:
            worst = max(quotes, key=lambda q: _FRESHNESS_RANK[q["freshness"]["status"]])
            freshness = dict(worst["freshness"])   # type: ignore[assignment]

        return {
            "content": "\n\n".join(parts),
            "freshness": freshness,
            "data": {
                "quotes": quotes,
                "trends": trends,
                "fundamentals": fundamentals,
                "not_found": not_found,
                "unavailable": unavailable,
                "invalid": invalid,
                "skipped": skipped,
                "explanation": "template" if notice else ("llm" if quotes else "none"),
            },
            "tools_called": tools,
            "usage": usage,
            "error": "quote_unavailable" if unavailable and not quotes else None,
            "state_updates": {"last_tickers": [q["symbol"] for q in quotes] or symbols, "pending_agent": None},
        }

    def _explain(self, state: AgentState, quotes: list[Quote], trends: dict[str, dict],
                 overview: bool = False, fundamentals: dict[str, Fundamentals] | None = None) -> tuple[str, dict, str]:
        """(explanation, token usage, a notice when it's the fixed text and not the LLM's)."""
        data = "\n".join(
            f"- {q['symbol']}: price {q['price']:.2f}, change {q['change']:+.2f} ({q['change_pct']:+.2f}%), "
            f"trading day {q['trading_day']}, source: {source_label(q)}"
            + (f", follows {OVERVIEW_FUNDS[q['symbol']]}" if overview else "")
            + (f". {describe_trend(trends[q['symbol']], trends[q['symbol']]['label'])}" if q["symbol"] in trends else "")
            + (f". {fundamentals_line(fundamentals[q['symbol']], q['price'])}" if q["symbol"] in (fundamentals or {}) else "")
            for q in quotes
        )
        fallback = NO_LLM_EXPLANATION + (f" {NO_LLM_TREND}" if trends else "")
        if fundamentals:
            shown = fundamental_values(next(iter(fundamentals.values())))
            fallback = " ".join(FUNDAMENTAL_EXPLANATIONS[k] for k in shown) + (f" {NO_LLM_TREND}" if trends else "")
        question = question_for(state, "market")
        messages = [
            SystemMessage(content=education_rules(state.get("profile")) + "\n\n" + MARKET_INSTRUCTIONS
                          + ("\n\n" + OVERVIEW_INSTRUCTIONS if overview else "")
                          + ("\n\n" + FUNDAMENTALS_INSTRUCTIONS if fundamentals else "")),
            HumanMessage(content=f"User question: {question}\n\n<quote_data>\n{data}\n</quote_data>"),
        ]
        try:
            response = get_llm(draft=True).invoke(messages)
        except llm_errors() as exc:
            log_event("agent_llm_fallback", level="WARNING", agent=self.name, error="llm_unavailable",
                      exception=type(exc).__name__)
            return fallback, {"input_tokens": 0, "output_tokens": 0}, LLM_NOTICE
        text = response.content if isinstance(response.content, str) else ""
        meta = getattr(response, "usage_metadata", None) or {}
        usage = {"input_tokens": int(meta.get("input_tokens", 0)), "output_tokens": int(meta.get("output_tokens", 0))}
        if not text.strip():
            return fallback, usage, LLM_NOTICE
        if not has_only_known_numbers(_NOT_FIGURES_RE.sub(" ", text), f"{data}\n{question}\n{state.get('user_query', '')}"):
            log_event("agent_llm_fallback", level="WARNING", agent=self.name, error="llm_ungrounded_figure")
            return fallback, usage, UNGROUNDED_NOTICE
        return text.strip(), usage, ""


# --------------------------------------------------------------------------- a whole portfolio

HOLDINGS_NOTICE = "_I couldn't get an explanation from the language model, so this is a standard one._"

HOLDINGS_INSTRUCTIONS = """\
Your task: explain to the user how the things they hold have moved, from the figures in <holdings>.
- Write one short paragraph on the overall picture, and one on what stands out, such as a large drop or \
holdings that moved in opposite directions.
- Use only those figures, and copy them exactly, but write a fall without its minus sign \
("fell 11.4%"). The user already sees them in a table, so don't list them all.
- The data has no reasons, so give none. Never predict, and never suggest buying, selling or changing anything.
- You don't know how much of each they hold, so don't judge the portfolio as a whole.
- End by saying that past moves don't tell what comes next. Keep it under 130 words."""


def holdings_facts(rows: list[dict]) -> str:
    """The headline figures over six months, from code."""
    known = [(r["changes"]["6 months"], r["ticker"]) for r in rows if r["changes"]["6 months"] is not None]
    if not known:
        return "There isn't six months of prices for any of these holdings."
    (high, best), (low, worst) = max(known), min(known)
    rose = sum(1 for change, _ in known if change > 0)
    text = f"Over the last 6 months, **{rose} of {len(known)}** rose."
    return text if len(known) == 1 else f"{text} The strongest was **{best}** ({high:+.1f}%) and the weakest **{worst}** ({low:+.1f}%)."


class HoldingsMarketAgent(BaseAgent):
    """The Market Analysis specialist looking at every holding, when the user asks on the Portfolio tab.
   It looks nothing up and works nothing out: the state's ``holding_trends`` are finished
    figures (``calculators.holding_trend``), without amounts, and it explains them."""

    name = "market"
    disclaimer = MARKET_DISCLAIMER

    def handle(self, state: AgentState) -> dict:
        text, usage = self._explain(state, state["holding_trends"])
        return {"content": text or f"{NO_LLM_TREND}\n\n{HOLDINGS_NOTICE}", "usage": usage,
                "data": {"explanation": "llm" if text else "template"}}

    def _explain(self, state: AgentState, rows: list[dict]) -> tuple[str, dict]:
        """(the LLM's explanation or "", token usage)."""
        def pct(value: float | None) -> str:
            return "unknown" if value is None else f"{value:+.1f}%"

        lines = [f"- {r['ticker']}" + (f" ({name})" if (name := market_api.security_name(r["ticker"])) else "") + ": "
                 + ", ".join(f"{label} {pct(change)}" for label, change in r["changes"].items())
                 + (f", largest drop in 6 months {r['largest_drop']:.1f}%" if r["largest_drop"] is not None else "") for r in rows]
        facts = f"{holdings_facts(rows)}\n" + "\n".join(lines)
        messages = [SystemMessage(content=education_rules(state.get("profile")) + "\n\n" + HOLDINGS_INSTRUCTIONS),
                    HumanMessage(content=f"<holdings>\n{facts}\n</holdings>")]
        try:
            response = get_llm(draft=True).invoke(messages)
        except llm_errors() as exc:
            log_event("agent_llm_fallback", level="WARNING", agent=self.name, error="llm_unavailable",
                      exception=type(exc).__name__)
            return "", {"input_tokens": 0, "output_tokens": 0}
        meta = getattr(response, "usage_metadata", None) or {}
        usage = {"input_tokens": int(meta.get("input_tokens", 0)), "output_tokens": int(meta.get("output_tokens", 0))}
        text = response.content.strip() if isinstance(response.content, str) else ""
        if text and not has_only_known_numbers(text, facts):
            log_event("agent_llm_fallback", level="WARNING", agent=self.name, error="llm_ungrounded_figure")
            return "", usage
        return text, usage


def _tool(ok: bool, cache_status: str, start: float, name: str) -> ToolCall:
    return {"name": name, "ok": ok, "cache_status": cache_status,   # type: ignore[typeddict-item]
            "latency_ms": int((time.perf_counter() - start) * 1000)}


def _notes(invalid: list[str], not_found: list[str], unavailable: list[str], skipped: list[str]) -> str:
    lines = []
    if invalid:
        lines.append(f"{', '.join(f'`{s}`' for s in invalid)} isn't a valid ticker symbol.")
    if not_found:
        lines.append(f"I couldn't find {', '.join(f'`{s}`' for s in not_found)}. Check the ticker symbol.")
    if unavailable:
        lines.append(
            f"No quote is available for {', '.join(f'`{s}`' for s in unavailable)} right now: the market-data "
            "providers didn't answer and there's no saved copy. Please try again later."
        )
    if skipped:
        lines.append(f"I looked up the first few tickers only; ask again for {', '.join(f'`{s}`' for s in skipped)}.")
    return "\n\n".join(lines)
