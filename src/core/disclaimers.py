"""Educational disclaimers. Every user-facing answer carries one.

Each answer gets its agent's fixed disclaimer, and then notes about this particular answer, picked in plain
code from what the turn did: never written or chosen by an LLM, so they can't be left out or softened.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

GENERAL_DISCLAIMER = (
    "ClariFi provides financial education, not personalized financial, investment, or tax advice. "
    "Consider speaking with a licensed professional before making decisions."
)

TAX_DISCLAIMER = (
    f"{GENERAL_DISCLAIMER} Tax rules change every year and depend on your personal circumstances, "
    "so check IRS.gov or a tax professional for your situation."
)

MARKET_DISCLAIMER = (
    f"{GENERAL_DISCLAIMER} Quotes may be delayed, and past performance doesn't predict future results."
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def combine(disclaimers: Iterable[str]) -> str:
    """Join disclaimers in order, keeping each sentence once.

    Used when one answer comes from several agents, e.g. Market and Tax: the shared general
    sentences appear once, followed by each agent's extra note. Never returns an empty string:
    with no non-empty input it returns ``GENERAL_DISCLAIMER``.
    """
    seen: set[str] = set()
    kept: list[str] = []
    for text in disclaimers:
        for sentence in _sentences(text or ""):
            key = " ".join(sentence.split()).casefold()
            if key not in seen:
                seen.add(key)
                kept.append(sentence)
    return " ".join(kept) if kept else GENERAL_DISCLAIMER


# --------------------------------------------------------------------------- notes for this answer


class NoteRule(NamedTuple):
    key: str
    when: str      # the signal that adds it, in words (shown on docs/prompts-and-disclaimers.html)
    text: str      # ``{...}`` parts are filled from the agent's data


NOTE_RULES: tuple[NoteRule, ...] = (
    NoteRule("advice", "The question asks whether to buy, sell or put money into something (any agent, or none).",
             "ClariFi can explain how people weigh a decision like this, but it can't tell you whether to buy or sell."),
    NoteRule("goal_return", "Goal Planning worked out a monthly amount: the return it used, assumed from the risk level "
             "or given by the user.",
             "The {rate} yearly return is an assumption, not a promise: real returns vary and can be negative."),
    NoteRule("short_timeline", "Goal Planning's timeline is shorter than `goals.short_timeline_years`.",
             "Money needed within a few years is usually kept out of investments that can fall in value."),
    NoteRule("own_portfolio", "Portfolio Analysis analyzed a portfolio the user uploaded or entered.",
             "These figures describe only the portfolio you loaded, not your whole financial situation."),
    NoteRule("sample_portfolio", "Portfolio Analysis analyzed one of the sample portfolios.",
             "This is a made-up sample portfolio for learning, and its prices are illustrative."),
    NoteRule("single_stock", "The analyzed portfolio has a single stock above `SINGLE_STOCK_FLAG_PCT` of its value (the Portfolio tab flags it too).",
             "Holding a large share in one company adds risk that spreading money across many investments can reduce."),
    NoteRule("prices_not_live", "Market Analysis answered from saved or sample prices (freshness `fallback`).",
             "These prices aren't live quotes: they're saved figures from {as_of}."),
    NoteRule("news_not_live", "News answered without a live search (saved headlines or sample pages).",
             "Live news wasn't available, so these aren't today's headlines."),
    NoteRule("headlines", "News showed headlines from a search, live or saved.",
             "Headlines summarize other publishers' reporting, and ClariFi doesn't check them."),
    NoteRule("tax_year", "A knowledge-base answer used an article written for a tax year.",
             "Tax figures here are for tax year {years}."),
    NoteRule("uncited", "A knowledge-base answer cites no source, and doesn't just say the topic isn't covered.",
             "This answer doesn't point to any of ClariFi's articles, so check it before relying on it."),
    NoteRule("unsupported_figures", "A knowledge-base answer states figures that its sources and the question don't contain, made-up examples aside.",
             "ClariFi couldn't find these figures in the articles it used, so check them before relying on them: {figures}."),
)
NOTES: dict[str, str] = {rule.key: rule.text for rule in NOTE_RULES}

ADVICE_QUESTION_RE = re.compile(
    r"\bshould (?:I|we) (?:buy|sell|invest|put|move|dump|get|hold|keep|go all in)\b"
    r"|\b(?:is|it's|is it) (?:now )?(?:a )?(?:good|bad|right|smart) (?:time |idea )?to (?:buy|sell|invest)\b"
    r"|\b(?:what|which) (?:stocks?|funds?|etfs?|shares?|crypto) (?:should|do you think) (?:I|we)\b"
    r"|\b(?:worth|good) (?:buying|investing in|a buy)\b|\ba (?:good|smart|safe|strong) (?:buy|investment)\b"
    r"|\bbuy, sell,? or hold\b|\b(?:hold or sell|sell or hold)\b"
    r"|\b(?:tell me|pick|give me|name) (?:\w+ ){0,3}best (?:\w+ ){0,2}(?:stock|fund|etf|share|investment|crypto)s?\b"
    r"|\bpick (?:one|a (?:stock|fund|etf)) for me\b"
    r"|\bdo you recommend\b", re.I)


def _percent(rate: float) -> str:
    return f"{rate * 100:.1f}".rstrip("0").rstrip(".") + "%"


def _notes_for_result(result: Mapping[str, Any]) -> list[str]:
    if result.get("error"):
        return []
    agent, data = result.get("agent"), result.get("data") or {}
    fresh = result.get("freshness") or {}
    notes: list[str] = []
    if agent == "goals" and data.get("monthly_contribution") is not None and data.get("annual_return") is not None:
        notes.append(NOTES["goal_return"].format(rate=_percent(float(data["annual_return"]))))
        if data.get("short_timeline"):
            notes.append(NOTES["short_timeline"])
    elif agent == "portfolio" and data.get("diversification_score") is not None:
        notes.append(NOTES["sample_portfolio" if data.get("source") == "sample" else "own_portfolio"])
        if (data.get("flags") or {}).get("stocks"):
            notes.append(NOTES["single_stock"])
    elif agent == "market" and fresh.get("status") == "fallback":
        notes.append(NOTES["prices_not_live"].format(as_of=str(fresh.get("as_of") or "an earlier date")[:10]))
    elif agent == "news" and fresh:
        if fresh.get("provider") in ("sample_data", "snapshot"):
            notes.append(NOTES["news_not_live"])
        if fresh.get("provider") in ("tavily", "snapshot") and result.get("citations"):
            notes.append(NOTES["headlines"])
    years = sorted({int(p["tax_year"]) for p in data.get("passages") or [] if isinstance(p, Mapping) and p.get("tax_year")})
    if years:
        notes.append(NOTES["tax_year"].format(years=" and ".join(str(y) for y in years)))
    if data.get("uncited"):
        notes.append(NOTES["uncited"])
    if data.get("unsupported_figures"):
        notes.append(NOTES["unsupported_figures"].format(figures=", ".join(data["unsupported_figures"])))
    return notes


def disclaimer_notes(question: str, results: Iterable[Mapping[str, Any]]) -> list[str]:
    """The notes for this answer, in order and each once: the advice note first, then each agent's, in the order
    the agents answered. Empty when nothing calls for one; the fixed disclaimer is always there anyway."""
    notes = [NOTES["advice"]] if ADVICE_QUESTION_RE.search(question or "") else []
    for result in results:
        notes += _notes_for_result(result)
    return list(dict.fromkeys(notes))
