"""Shared types for the graph and the UI.

Everything kept in graph state is a plain dict, list, or string (messages aside), so the
checkpointer can serialize it.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

AgentName = Literal["finance_qa", "portfolio", "market", "goals", "news", "tax_qa"]
AGENT_NAMES: tuple[AgentName, ...] = ("finance_qa", "portfolio", "market", "goals", "news", "tax_qa")


class Citation(TypedDict):
    title: str
    source: str              # publisher, e.g. "ClariFi Knowledge Base"
    category: str | None     # knowledge-base category; None for news
    url: str | None
    kind: Literal["kb", "news"]
    article_id: NotRequired[str | None]   # the Knowledge tab article a "kb" source opens


class Freshness(TypedDict):
    status: Literal["live", "cached", "fallback"]
    as_of: str               # ISO 8601 timestamp of the data itself, not of this request
    provider: str            # "alpha_vantage" | "yfinance" | "tavily" | "snapshot" | "sample_data"


class ToolCall(TypedDict):
    name: str
    ok: bool
    cache_status: Literal["hit", "miss", "fallback", "n/a"]
    latency_ms: int


class AgentResult(TypedDict):
    agent: AgentName
    content: str             # markdown, without the disclaimer
    citations: list[Citation]
    data: dict               # structured values for cards and charts; {} if none
    freshness: Freshness | None
    tools_called: list[ToolCall]
    usage: dict              # {"input_tokens": int, "output_tokens": int}
    latency_ms: int
    disclaimer: str          # never empty
    needs_input: bool        # True when content is a clarifying question
    error: str | None        # short internal code, e.g. "llm_unavailable"


RiskTolerance = Literal["conservative", "balanced", "growth"]   # same words as risk_profile in 2.3
KnowledgeLevel = Literal["beginner", "intermediate"]


class ProfileGoal(TypedDict):
    name: str                # e.g. "Emergency fund"
    target: float            # dollars
    years: float             # time horizon


class UserProfile(TypedDict):
    """Who the user is. Set on the Profile tab; until it's saved the app stays locked."""

    risk_tolerance: RiskTolerance | None              # None until the user sets it
    knowledge_level: KnowledgeLevel                   # default "beginner"
    source: Literal["default", "profile", "chat"]     # where the risk tolerance came from
    name: NotRequired[str]                            # first name or nickname; never logged
    goals: NotRequired[list[ProfileGoal]]


def default_profile() -> UserProfile:
    return {"risk_tolerance": None, "knowledge_level": "beginner", "source": "default",
            "name": "", "goals": []}


def last_write(current: Any, new: Any) -> Any:
    """Reducer for keys two specialists may both write when they run side by side."""
    return new


def merge_results(current: list[AgentResult] | None, new: list[AgentResult] | None) -> list[AgentResult]:
    """Reducer for ``agent_results``: ``None`` resets the list, anything else is appended.

    The first graph node writes ``None`` each turn; without that reset the checkpointer would
    carry old results into every later answer.
    """
    if new is None:
        return []
    return list(current or []) + list(new)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]   # conversation, across turns
    user_query: str
    request_id: str
    route: dict              # RouteDecision as a dict
    agent_results: Annotated[list[AgentResult], merge_results]   # this turn only
    portfolio: dict | None   # {"name", "source": "sample"|"upload"|"manual", "risk_profile", "holdings": [...]}, src/agents/portfolio.py
    profile: UserProfile     # who the user is; kept across turns of a thread
    request: dict | None     # {"button", "details"} when a button, not a typed message, started this turn; this turn only
    portfolio_metrics: dict  # calculators.portfolio_metrics, for the Portfolio tab's explanation
    holding_trends: list[dict]   # calculators.holding_trend per holding, for the tab's market update
    goal: Annotated[dict | None, last_write]   # goal parameters collected so far
    last_tickers: Annotated[list[str], last_write]
    pending_agent: Annotated[AgentName | None, last_write]   # the agent waiting for the user's reply
    pending_question: dict | None     # {"question", "choices", "tickers"}: the app asked what the user meant
    portfolio_ok: str | None   # the user's own portfolio they allowed the LLM to see, as a fingerprint
    retries: int             # times the evaluation sent this turn's answer back (at most once)
    final: dict              # the TurnResult for this turn


class TurnResult(TypedDict):
    answer: str
    disclaimer: str
    agents: list[AgentName]
    citations: list[Citation]
    results: list[AgentResult]
    trace: dict              # the turn's log record
    question: NotRequired[str]        # the message as kept, with private numbers removed
    choices: NotRequired[list[str]]   # replies to offer as buttons
    approval: NotRequired[dict]       # {"question"}: waiting for a yes or no before holdings reach the LLM
    disclaimer_notes: NotRequired[list[str]]   # notes about this answer, shown after the disclaimer
