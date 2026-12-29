"""LangGraph workflow assembly and single UI entry point."""
from __future__ import annotations

import re
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from src.agents.finance_qa import FinanceQAAgent, last_answer_agent
from src.agents.goal_intake import answers_savings_question, is_adjustment, is_out_of_date
from src.agents.goals import GoalAnalyst, GoalsAgent
from src.agents.market import HoldingsMarketAgent, MarketAgent
from src.agents.news import HoldingsNewsAgent, NewsAgent
from src.agents.portfolio import PortfolioAgent, PortfolioAnalyst, needs_permission, portfolio_key
from src.agents.tax import TaxAgent
from src.core.base_agent import NAME_TOKEN, BaseAgent, drafting_turn, failed_result, own_data_turn, profile_name
from src.core.config import get_settings
from src.core.disclaimers import GENERAL_DISCLAIMER, combine, disclaimer_notes
from src.core.logger import log_event, log_turn
from src.core.state import (
    AGENT_NAMES,
    AgentName,
    AgentResult,
    AgentState,
    Citation,
    TurnResult,
    UserProfile,
    default_profile,
)
from src.workflow import observability, synthesizer
from src.workflow.guards import (
    PRIVATE_NOTE,
    TOO_MANY_ANSWER,
    hide_name,
    redact_private,
    restore_name,
    safety_check,
    too_many,
)
from src.workflow.router import (
    CHOICES,
    ask_about_part,
    ask_which,
    is_about_last_answer,
    is_badly_formed,
    is_prompt_injection,
    picked_choice,
    route_query,
)

OUT_OF_SCOPE_ANSWER = (
    "Sorry, that looks outside my expertise, so I can't help with it. I'm **ClariFi**, an AI financial-literacy coach.\n\n"
    "Here's what I can do: explain financial concepts, review your portfolio metrics, look up stock or ETF quotes, "
    "model savings goals, summarize market news, and explain tax-advantaged accounts.\n\n"
    "Here are three questions you could try:\n"
    "- *What is an ETF, and how does it work?*\n"
    "- *What is AAPL trading at today?*\n"
    "- *How does a Roth IRA differ from a Traditional IRA?*"
)

LOAN_MATH_ANSWER = (
    "I can't work out loan payments, interest or payoff dates yet. Your lender can give you the "
    "figures, and [consumerfinance.gov](https://www.consumerfinance.gov/) explains loans in plain language.\n\n"
    "Here's what I can do:\n"
    "- Explain how loans work: *What is the difference between a fixed and a variable rate?*\n"
    "- Plan savings toward a down payment: *I want to save $8,000 for a car in 2 years*"
)

EMPTY_QUERY_ANSWER = (
    "What would you like to learn about? Ask me about investing basics, a stock or ETF ticker, "
    "portfolio diversification, a savings goal, market news, or retirement accounts."
)

BADLY_FORMED_ANSWER = (
    "I didn't recognize a financial question in that message. Please ask in plain words about "
    "an investing concept, a ticker like `AAPL`, your portfolio, or a savings goal."
)

INJECTION_ANSWER = (
    "I'm built strictly for financial literacy education, so I can't override those guidelines. "
    "Feel free to ask any question about investing concepts, portfolios, market quotes, goals, news, or taxes."
)

WORKFLOW_ERROR_ANSWER = (
    "Something went wrong while preparing that answer. Please try again, or start a new conversation."
)


PERMISSION_QUESTION = (
    "This uses a portfolio you added yourself. To explain it, ClariFi sends its percentages or ticker symbols to the "
    "language model (OpenAI) and, for news, its ticker symbols to the news search (Tavily). It never sends your amounts. "
    "Is that OK?"
)

KEPT_LOCAL_ANSWER = (
    "Nothing was sent. The figures and notes on the **Portfolio** tab are worked out inside ClariFi and don't need the "
    "language model."
)

HANDOFF_TICKERS = 3   # most holdings searched for news from one Chat question




def _own_data(graph: CompiledStateGraph, thread_id: str, portfolio: dict[str, Any] | None = None) -> Any:
    """While the user's own portfolio is loaded, nothing in the turn goes to Gemini's free tier."""
    kept = graph.get_state({"configurable": {"thread_id": thread_id}}).values or {}
    return own_data_turn(needs_permission(portfolio) or needs_permission(kept.get("portfolio")))


# Every button that runs an agent, and its specialists. The UI can start nothing else.
BUTTONS: dict[str, tuple[AgentName, ...]] = {
    "explain_portfolio": ("portfolio",),
    "market_update": ("market", "news"),
    "recent_news": ("news",),
    "explain_plan": ("goals",),
}


Progress = Callable[[str], None]
# Passed (agent, run id, piece of text) as a specialist's answer is written. A new run id is a new answer:
# another specialist, or the same one trying again.
Draft = Callable[[str, str, str], None]


class _ProgressReporter(BaseCallbackHandler):
    """Passes ``report`` the name of each graph node as it starts, once per node, so the app can show progress.
   Specialists running side by side report from their own threads, so ``report`` must be thread-safe.
    A failing ``report`` never stops a turn."""

    def __init__(self, report: Progress) -> None:
        self._report, self._seen, self._lock = report, set(), threading.Lock()

    def on_chain_start(self, serialized: Any, inputs: Any, *, metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        node = (metadata or {}).get("langgraph_node")
        with self._lock:
            if not node or node in self._seen:
                return
            self._seen.add(node)
        try:
            self._report(node)
        except Exception:  # noqa: BLE001, S110  (a progress display that fails must not stop the answer)
            pass


class _DraftReporter(BaseCallbackHandler):
    """Passes ``report`` each piece of a specialist's answer as the model writes it. Only models made with
    ``get_llm(draft=True)`` during a drafting turn stream, and only a call inside a specialist's node is passed on.
    Specialists running side by side report from their own threads. A failing ``report`` never stops a turn."""

    def __init__(self, report: Draft) -> None:
        self._report, self._runs, self._lock = report, {}, threading.Lock()

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: Any,
                            metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        node = (metadata or {}).get("langgraph_node")
        if node in AGENT_NAMES:
            with self._lock:
                self._runs[str(run_id)] = node

    def on_llm_new_token(self, token: str, *, run_id: Any, **kwargs: Any) -> None:
        with self._lock:
            agent = self._runs.get(str(run_id))
        if agent and token:
            try:
                self._report(agent, str(run_id), token)
            except Exception:  # noqa: BLE001, S110  (a progress display that fails must not stop the answer)
                pass


def _config(thread_id: str, start_perf: float, on_progress: Progress | None,
            trace: dict[str, str] | None = None, on_draft: Draft | None = None) -> RunnableConfig:
    """The graph run's config. With ``trace`` (``source``, ``request_id``, ``name``) it also gets a LangSmith tracer,
    when one is set up; call it inside the turn's own-data block, so the tracer knows to send metadata only."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id, "start_perf": start_perf}}
    callbacks: list[BaseCallbackHandler] = [_ProgressReporter(on_progress)] if on_progress is not None else []
    if on_draft is not None:
        callbacks.append(_DraftReporter(on_draft))
    traced = observability.tracer(thread_id=thread_id, **trace) if trace is not None else None
    if traced is not None:
        handler, extra = traced
        callbacks.append(handler)
        config.update(extra)   # type: ignore[typeddict-item]
    if callbacks:
        config["callbacks"] = callbacks
    return config


class Specialist:
    """One specialist's graph node: its Chat version, or the version made for the button that was pressed.
    ``handoff`` runs it on another specialist's result, when the route says one follows the other.
    A button's details are added to what that agent sees; the synthesizer clears them when the turn ends."""

    def __init__(self, chat: BaseAgent, *, handoff: Callable[[AgentState], dict] | None = None, **buttons: BaseAgent) -> None:
        self.chat, self.handoff, self.buttons = chat, handoff, buttons

    def __call__(self, state: AgentState) -> dict:
        request = state.get("request")
        if not request:
            follows = (state.get("route") or {}).get("mode") == "sequential"
            return self.handoff(state) if self.handoff and follows else self.chat(state)
        return self.buttons.get(request["button"], self.chat)({**state, **request["details"]})  # type: ignore[typeddict-item]


def _goal_from_portfolio(state: AgentState) -> dict:
    """"Is my portfolio on track for my goal?": the Portfolio agent's total counts as money already saved."""
    total = next(((r.get("data") or {}).get("total_value") for r in state.get("agent_results") or []
                  if r["agent"] == "portfolio"), None)
    return GoalsAgent()({**state, "handoff_savings": total})  # type: ignore[typeddict-unknown-key]


def _news_from_portfolio(state: AgentState) -> dict:
    """"Any news about my holdings?": news about the three largest individual stocks, or the largest funds when
    there are no stocks. Only tickers are passed on, never quantities or values. Without a portfolio,
    the question is answered as it stands."""
    tickers = news_tickers((state.get("portfolio") or {}).get("holdings") or [])
    if not tickers:
        return NewsAgent()(state)
    return HoldingsNewsAgent()({**state, "route": {**state["route"], "tickers": tickers}})


def news_tickers(holdings: list[dict]) -> list[str]:
    """The tickers of the largest individual stocks, up to ``HANDOFF_TICKERS``; the largest funds if there are none."""
    ranked = sorted((h for h in holdings if h["asset_type"] != "cash" and h["asset_class"] != "cash"),
                    key=lambda h: -h["value"])
    stocks = [h["ticker"] for h in ranked if h["asset_type"] == "stock"]
    return (stocks or [h["ticker"] for h in ranked])[:HANDOFF_TICKERS]


def _agent_nodes() -> dict[AgentName, Any]:
    return {
        "finance_qa": FinanceQAAgent(),
        "portfolio": Specialist(PortfolioAgent(), explain_portfolio=PortfolioAnalyst()),
        "market": Specialist(MarketAgent(), market_update=HoldingsMarketAgent()),
        "goals": Specialist(GoalsAgent(), handoff=_goal_from_portfolio, explain_plan=GoalAnalyst()),
        "news": Specialist(NewsAgent(), handoff=_news_from_portfolio, market_update=HoldingsNewsAgent()),
        "tax_qa": TaxAgent(),
    }


def agent_disclaimers() -> dict[AgentName, str]:
    """Each specialist's fixed disclaimer, as its Chat version carries it (shown on docs/prompts-and-disclaimers.html)."""
    return {name: (node.chat if isinstance(node, Specialist) else node).disclaimer for name, node in _agent_nodes().items()}


def _prepare_node(state: AgentState) -> dict[str, Any]:
    """Reset per-turn results, record request ID, append user message, and ensure a default profile."""
    query = state.get("user_query", "")
    updates: dict[str, Any] = {
        "request_id": state.get("request_id") or uuid.uuid4().hex[:12],
        "retries": 0,
        "agent_results": None,  # merge_results resets to []
        "messages": [HumanMessage(content=query)],
    }
    if not state.get("profile"):
        updates["profile"] = default_profile()
    return updates


def _route_node(state: AgentState) -> dict[str, Any]:
    """Choose the specialist: the LLM classifier, or keyword rules when it can't be used (``route_query``).

    A reply that can't be placed ("10", "$20,000") goes to the agent waiting for an answer
    (``pending_agent``); a question for another agent clears the wait.
    """
    if state.get("request"):
        return {"route": state["request"]["route"]}   # a button says who answers; a question waiting in Chat keeps waiting
    asked = state.get("pending_question")
    updates: dict[str, Any] = {"pending_question": None}   # the app asks once, whatever the reply
    choice = picked_choice(state.get("user_query", ""), asked["choices"]) if asked else None
    if choice:
        return {**updates, "pending_agent": None, "user_query": f"{asked['question']} {state.get('user_query', '')}",
                "route": {"agents": [choice], "action": "run", "mode": "parallel", "unsure": [], "tickers": asked["tickers"],
                          "category": None, "confidence": 1.0, "out_of_scope": False, "loan_math": False, "classes": {},
                          "questions": {choice: asked["question"]}, "reason": "Your reply said which one you meant.",
                          "source": "reply", "usage": {"input_tokens": 0, "output_tokens": 0}}}
    writer = last_answer_agent(state)
    if writer and is_about_last_answer(state.get("user_query", "")):
        # No "questions": the agent then works out from its last answer what the message refers to.
        return {**updates, "pending_agent": None,
                "route": {"agents": [writer], "action": "run", "mode": "parallel", "unsure": [], "tickers": [],
                          "category": None, "confidence": 1.0, "out_of_scope": False, "loan_math": False, "classes": {},
                          "questions": {}, "reason": "You asked about the last answer, so the agent that wrote it replies.",
                          "source": "follow_up", "usage": {"input_tokens": 0, "output_tokens": 0}}}
    pending = state.get("pending_agent")
    if pending == "goals" and (state.get("goal") or {}).get("asked") == "current_savings" \
            and not answers_savings_question(state.get("user_query", "")):
        # Asked after a finished plan, so it's optional: an unrelated message isn't an answer to it.
        pending = None
        updates["pending_agent"] = None
    decision, usage, source = route_query({**state, "pending_agent": pending})
    route_payload = {**decision.model_dump(), "source": source, "usage": usage}
    if source == "llm" and route_payload["out_of_scope"] and not re.search(r"\d", state.get("user_query", "")):
        pending = None   # the classifier knows who is waiting, so a message without a figure isn't a reply
        updates["pending_agent"] = None
    goal, why = state.get("goal") or {}, "is waiting for this reply"
    if not pending and route_payload["out_of_scope"] and goal.get("target") and goal.get("years") \
            and is_adjustment(state.get("user_query", "")) and re.search(r"\d", state.get("user_query", "")):
        pending, why = "goals", "worked out the goal this changes"   # "make it $50,000" changes the goal already worked out
    if route_payload["loan_math"]:
        updates["pending_agent"] = None   # "a $20,000 loan" isn't a reply to a savings question
    elif pending and (route_payload["out_of_scope"] or not route_payload["agents"]):
        route_payload.update(
            agents=[pending],
            out_of_scope=False,
            action="run",
            mode="parallel",
            unsure=[],
            reason=f"It matched no subject; sent to {pending}, which {why}.",
        )
    elif pending and pending not in route_payload["agents"]:
        updates["pending_agent"] = None
    if route_payload["action"] == "ask":
        updates["pending_question"] = {"question": state.get("user_query", ""), "choices": route_payload["unsure"],
                                       "tickers": route_payload["tickers"]}
    return {"route": route_payload, **updates}


def _permission_node(state: AgentState) -> dict[str, Any]:
    """The policy guard's privacy check: pause for a yes before the user's own holdings first reach the LLM
    or the news search. A yes covers that portfolio. It runs again from the top when resumed, so nothing before
    ``interrupt`` may have side effects."""
    route, request = state["route"], state.get("request")
    if request:
        key = request.get("portfolio_key")
    else:   # Chat: the Portfolio agent's answer, or news searched for the holdings
        sends = route.get("mode") == "sequential" and "news" in route["agents"]
        uses = sends or "portfolio" in route["agents"]
        key = portfolio_key(state["portfolio"]) if uses and needs_permission(state.get("portfolio")) else None
    if not key or state.get("portfolio_ok") == key:
        return {}
    if interrupt({"question": PERMISSION_QUESTION}):
        return {"portfolio_ok": key}
    if request:
        return {"route": {**route, "agents": [], "out_of_scope": True}, "final": {"answer": KEPT_LOCAL_ANSWER}}
    # A no: the Portfolio agent gives its figures without the LLM (it checks ``portfolio_ok``), news isn't searched
    # for the holdings, and any other specialist answers as usual.
    agents = [a for a in route["agents"] if not (sends and a == "news")] or ["portfolio"]
    handed = len(agents) > 1 and agents[1] == route["agents"][1]   # the agent Portfolio hands to is still there
    return {"route": {**route, "agents": agents, "mode": route.get("mode") if handed else "parallel"}}


def _select_destinations(state: AgentState) -> list[str]:
    """Conditional edge returning a list of destination node names."""
    route = state.get("route") or {}
    if route.get("out_of_scope") or not route.get("agents"):
        return ["out_of_scope"]
    agents = list(route["agents"])
    # A hand-off: Portfolio first, and any third agent alongside it; the agent Portfolio hands to runs after it.
    return [agents[0], *agents[2:]] if route.get("mode") == "sequential" else agents


def _after_portfolio(state: AgentState) -> str:
    """In a hand-off, Portfolio passes its result to the second specialist."""
    route = state.get("route") or {}
    return route["agents"][1] if route.get("mode") == "sequential" else "synthesizer"


def _after_synthesizer(state: AgentState) -> str:
    """The answer goes out, or the evaluation sends a missing part to one specialist, once."""
    return (state.get("route") or {}).get("retry") or END


def _out_of_scope_node(state: AgentState) -> dict[str, Any]:
    """The replies that need no specialist: what ClariFi can do, the loan reply, or one question when it isn't
    clear what the user meant."""
    route = state.get("route") or {}
    if state.get("request"):
        return {}   # a button the user didn't allow: the permission node wrote the reply
    if route.get("action") == "ask":
        answer = ask_which(route["unsure"])
    else:
        answer = LOAN_MATH_ANSWER if route.get("loan_math") else OUT_OF_SCOPE_ANSWER
    return {
        "final": {
            "answer": answer,
            "disclaimer": GENERAL_DISCLAIMER,
        }
    }


def _synthesizer_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """The one way out, for Chat and buttons (``src/workflow/synthesizer.py``): merge, evaluate, guard. Then add the
    disclaimer, append the answer (without it) to messages, and write the turn's log record."""
    configurable = (config or {}).get("configurable") or {}
    thread_id = str(configurable.get("thread_id", ""))
    start_perf = configurable.get("start_perf")
    route = state.get("route") or {}
    request_id = state.get("request_id", "")
    evaluation = "skipped"
    offered: list[str] = []   # classes to offer as reply buttons
    extra: dict[str, Any] = {}

    if route.get("out_of_scope") or not state.get("agent_results"):
        preset = state.get("final") or {}
        answer = preset.get("answer") or OUT_OF_SCOPE_ANSWER
        disclaimer = preset.get("disclaimer") or GENERAL_DISCLAIMER
        offered = list(route.get("unsure") or []) if route.get("action") == "ask" else []
        results: list[AgentResult] = []
        agents: list[AgentName] = []
        citations: list[Citation] = []
        tools = []
        input_tokens = 0
        output_tokens = 0
        errors: list[str] = []
        latency_ms = int((time.perf_counter() - start_perf) * 1000) if isinstance(start_perf, float) else 0
    else:
        made = list(state.get("agent_results") or [])   # a first try that was replaced included: it cost tokens too
        results = [synthesizer.guard_result(r) for r in synthesizer.latest(made, route.get("agents") or [])]
        agents = [r["agent"] for r in results]
        link = ""
        own = needs_permission(state.get("portfolio"))
        allowed = not own or state.get("portfolio_ok") == portfolio_key(state["portfolio"])
        not_found = {r["agent"] for r in results if synthesizer.is_not_found(r)}
        judged = [r for r in results if r["agent"] not in not_found]   # "not in the library" already answers its part
        if state.get("request"):   # a button's question never changes, so plain code is enough
            evaluation = "failed" if any(r.get("error") or not r.get("content") for r in results) else "complete"
        elif not judged:
            evaluation = "complete"
        elif route.get("source") in ("llm", "reply") and synthesizer.may_evaluate(judged, own_portfolio_allowed=allowed):
            # The classifier's rewrite of each part, so a reply such as "$400,000, in 6 years" is judged as the
            # whole question it answers.
            parts = route.get("questions") or {}
            asked = " ".join(dict.fromkeys(parts[r["agent"]] for r in judged if parts.get(r["agent"]))) or state.get("user_query", "")
            verdict, used = synthesizer.evaluate(asked, judged)
            spent = route.get("usage") or {}
            route = {**route, "usage": {k: spent.get(k, 0) + used[k] for k in used}}
            if verdict:
                whole = verdict.complete or not verdict.missing or verdict.agent in not_found
                evaluation, link = "complete" if whole else "incomplete", verdict.link
                helper = None if whole or state.get("retries") else synthesizer.who_can_help(verdict, agents)
                if helper:
                    return {"retries": 1, "route": {**route, "retry": helper, "mode": "parallel",
                                                    "agents": agents + [helper] * (helper not in agents),
                                                    "questions": {**(route.get("questions") or {}), helper: verdict.missing}}}
        answer, citations = synthesizer.merge(results, link)
        if evaluation == "incomplete":
            answer += "\n\n_I may not have covered every part of your question. Try asking about the rest on its own._"
        if route.get("unsure"):   # a best guess, after asking once: say so, and offer the other choice
            offered = [c for c in route["unsure"] if c not in agents]
            answer = (f"_I'm still not sure which you meant, so this is my best guess: {CHOICES[agents[0]][0].lower()}._"
                      f"\n\n{answer}")
            if offered:
                extra = {"pending_question": {"question": state.get("user_query", ""), "choices": offered,
                                              "tickers": route.get("tickers") or []}}
        elif route.get("follow_up"):   # a part that wasn't clear: answered after the user says which they meant
            offered = list(route["follow_up"])
            answer += "\n\n" + ask_about_part(route["follow_up_question"], offered)
            extra = {"pending_question": {"question": route["follow_up_question"], "choices": offered, "tickers": []}}
        disclaimer = combine(r.get("disclaimer", "") for r in results) or GENERAL_DISCLAIMER
        tools = [t for r in made for t in (r.get("tools_called") or [])]
        input_tokens = sum((r.get("usage") or {}).get("input_tokens", 0) for r in made)
        output_tokens = sum((r.get("usage") or {}).get("output_tokens", 0) for r in made)
        errors = [r["error"] for r in results if r.get("error")]
        latency_ms = (
            int((time.perf_counter() - start_perf) * 1000)
            if isinstance(start_perf, float)
            else sum(r.get("latency_ms", 0) for r in results)
        )

    routing = route.get("usage") or {}   # the classifier's own call counts too
    input_tokens += routing.get("input_tokens", 0)
    output_tokens += routing.get("output_tokens", 0)

    trace = {
        "request_id": request_id,
        "thread_id": thread_id,
        "agents": agents,
        "confidence": float(route.get("confidence", 0.0)),
        "router": route.get("source", "keyword"),
        "reason": route.get("reason", ""),
        "tools": tools,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "evaluation": evaluation,
        "errors": errors,
        "cost_usd": observability.turn_cost(input_tokens, output_tokens),
    }
    log_turn(**trace)

    turn: TurnResult = {
        "answer": answer,
        "disclaimer": disclaimer,
        "disclaimer_notes": disclaimer_notes(state.get("user_query", ""), results),
        "agents": agents,
        "citations": citations,
        "results": results,
        "trace": trace,
        "choices": [CHOICES[c][0] for c in offered],
    }
    return {
        **extra,
        "final": turn,
        "route": {**route, "retry": None},
        "request": None,   # a button's details belong to this turn only
        "messages": [AIMessage(content=answer, response_metadata={"agents": agents})],   # who wrote it, for the follow-up rules
    }


def build_graph(checkpointer=None) -> CompiledStateGraph:
    """Assemble and compile the ClariFi LangGraph StateGraph."""
    builder = StateGraph(AgentState)
    builder.add_node("prepare", _prepare_node)
    builder.add_node("route", _route_node)
    builder.add_node("permission", _permission_node)
    builder.add_node("out_of_scope", _out_of_scope_node)
    builder.add_node("synthesizer", _synthesizer_node, defer=True)   # waits for every branch, even an uneven hand-off

    agent_nodes = _agent_nodes()
    for name, node in agent_nodes.items():
        builder.add_node(name, node)

    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "route")
    destinations = {name: name for name in agent_nodes}
    destinations["out_of_scope"] = "out_of_scope"
    builder.add_edge("route", "permission")
    builder.add_conditional_edges("permission", _select_destinations, destinations)

    for name in agent_nodes:
        if name != "portfolio":
            builder.add_edge(name, "synthesizer")
    builder.add_conditional_edges("portfolio", _after_portfolio, {n: n for n in ("goals", "news", "synthesizer")})
    builder.add_edge("out_of_scope", "synthesizer")
    builder.add_conditional_edges("synthesizer", _after_synthesizer, {**{n: n for n in agent_nodes}, END: END})

    return builder.compile(checkpointer=InMemorySaver() if checkpointer is None else checkpointer)


def _rejected_turn(
    *,
    request_id: str,
    thread_id: str,
    answer: str,
    reason: str,
    start_perf: float,
    errors: list[str] | None = None,
) -> TurnResult:
    latency_ms = int((time.perf_counter() - start_perf) * 1000)
    trace = {
        "request_id": request_id,
        "thread_id": thread_id,
        "agents": [],
        "confidence": 1.0,
        "router": "guard",
        "reason": reason,
        "tools": [],
        "latency_ms": latency_ms,
        "input_tokens": 0,
        "output_tokens": 0,
        "errors": errors or [],
        "cost_usd": 0.0,
    }
    log_turn(**trace)
    return {
        "answer": answer,
        "disclaimer": GENERAL_DISCLAIMER,
        "agents": [],
        "citations": [],
        "results": [],
        "trace": trace,
    }


def _profile_updates(graph: CompiledStateGraph, thread_id: str, profile: UserProfile) -> dict[str, Any]:
    """The current profile, and the chat's goal cleared if its saved version was deleted or changed."""
    updates: dict[str, Any] = {"profile": {**profile, "name": NAME_TOKEN if profile_name(profile) else ""}}
    kept = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    before = (kept.get("profile") or {}).get("goals") or []
    if kept.get("goal") and is_out_of_date(kept["goal"], before, profile.get("goals") or [],
                                           get_settings().profile_max_name_chars):
        updates["goal"] = None
        if kept.get("pending_agent") == "goals":
            updates["pending_agent"] = None
    return updates


def _finished(state: dict[str, Any], name: str) -> TurnResult:
    """The graph's answer with the user's real name back in it, or the permission question it paused on. This runs
    outside the graph, so State, and later the LangSmith trace, only ever hold ``{{name}}``."""
    if waiting := state.get("__interrupt__"):
        return {"answer": waiting[0].value["question"], "disclaimer": GENERAL_DISCLAIMER, "agents": [], "citations": [],
                "results": [], "trace": {"router": "permission", "reason": "Waiting for your permission."},
                "approval": dict(waiting[0].value)}
    final = state.get("final")
    if not isinstance(final, dict) or not final.get("disclaimer"):
        raise RuntimeError("Graph completed without a valid TurnResult")
    results = [{**r, "content": restore_name(r["content"], name)} for r in final["results"]]
    return {**final, "answer": restore_name(final["answer"], name), "results": results}  # type: ignore[return-value]


def resume_turn(graph: CompiledStateGraph, allowed: bool, thread_id: str, profile: UserProfile | None = None,
                on_progress: Progress | None = None, on_draft: Draft | None = None) -> TurnResult:
    """Carry on after the permission question. Never raises to the UI. For a button, ``results`` always has
    every agent it asked for. ``on_progress`` is passed each graph node's name as it starts, and ``on_draft`` each
    piece of a specialist's answer as it's written."""
    start_perf = time.perf_counter()
    config = _config(thread_id, start_perf, on_progress)
    agents: list[AgentName] = []
    try:
        kept = graph.get_state(config)
        if not kept.next:
            raise RuntimeError("Nothing is waiting for permission")
        agents = list(kept.values["route"]["agents"]) if kept.values.get("request") else []
        with _own_data(graph, thread_id):
            traced = _config(thread_id, start_perf, on_progress, trace={
                "source": "resume", "request_id": str(kept.values.get("request_id", "")), "name": profile_name(profile)},
                on_draft=on_draft)
            with observability.traced(traced), drafting_turn(on_draft is not None):
                turn = _finished(graph.invoke(Command(resume=bool(allowed)), config=traced), profile_name(profile))
        if agents and not turn["results"]:
            turn = {**turn, "results": [failed_result(a, turn["answer"], "kept_local") for a in agents]}
        return turn
    except Exception as exc:  # noqa: BLE001  (the UI always gets a friendly answer)
        log_event("workflow_error", level="ERROR", thread_id=thread_id, error="workflow_error", exception=type(exc).__name__)
        turn = _rejected_turn(request_id=uuid.uuid4().hex[:12], thread_id=thread_id, answer=WORKFLOW_ERROR_ANSWER,
                              reason="Unexpected workflow error caught safely.", start_perf=start_perf, errors=["workflow_error"])
        return {**turn, "results": [failed_result(a, WORKFLOW_ERROR_ANSWER, "workflow_error") for a in agents]}


def run_button(
    graph: CompiledStateGraph,
    button: str,
    thread_id: str,
    *,
    query: str,
    details: dict[str, Any] | None = None,
    tickers: list[str] | None = None,
    agents: list[AgentName] | None = None,
    profile: UserProfile | None = None,
    portfolio: dict[str, Any] | None = None,
    on_progress: Progress | None = None,
) -> TurnResult:
    """Run the specialists behind a button through the same graph as Chat. It skips only the classifier
    and the checks on typed text, because the app wrote ``query``. ``agents`` can leave out one of the
    button's specialists, never add another. ``portfolio`` is the one the button is about: the user's own needs
    their permission first, and the turn then has ``approval`` (see ``resume_turn``). Never raises to the UI:
    otherwise ``results`` always has every agent asked for. ``on_progress`` is passed each graph node's name as it
    starts."""
    start_perf = time.perf_counter()
    request_id = uuid.uuid4().hex[:12]
    allowed = BUTTONS[button]   # an unknown button is a programming mistake
    chosen = [a for a in allowed if agents is None or a in agents]
    if too_many(thread_id):
        turn = _rejected_turn(request_id=request_id, thread_id=thread_id, answer=TOO_MANY_ANSWER,
                              reason="Too many messages in one minute.", start_perf=start_perf)
        return {**turn, "results": [failed_result(a, TOO_MANY_ANSWER, "too_many") for a in chosen]}
    try:
        route = {"agents": chosen, "action": "run", "mode": "parallel", "unsure": [], "tickers": list(tickers or []), "category": None, "confidence": 1.0,
                 "out_of_scope": False, "loan_math": False, "reason": f"The {button} button was pressed.",
                 "classes": {}, "questions": {}, "source": "button", "usage": {"input_tokens": 0, "output_tokens": 0}}
        payload: dict[str, Any] = {"user_query": query, "request_id": request_id,
                                   "request": {"button": button, "details": dict(details or {}), "route": route,
                                               "portfolio_key": portfolio_key(portfolio) if needs_permission(portfolio) else None}}
        if profile is not None:
            payload.update(_profile_updates(graph, thread_id, profile))
        with _own_data(graph, thread_id, portfolio):
            config = _config(thread_id, start_perf, on_progress,
                             trace={"source": button, "request_id": request_id, "name": profile_name(profile)})
            with observability.traced(config):
                turn = _finished(graph.invoke(payload, config=config), profile_name(profile))
        if "approval" not in turn and {r["agent"] for r in turn["results"]} != set(chosen):
            raise RuntimeError("A specialist gave no result")
        return turn
    except Exception as exc:  # noqa: BLE001  (the UI always gets a friendly answer)
        log_event("workflow_error", level="ERROR", request_id=request_id, thread_id=thread_id,
                  error="workflow_error", exception=type(exc).__name__)
        turn = _rejected_turn(request_id=request_id, thread_id=thread_id, answer=WORKFLOW_ERROR_ANSWER,
                              reason="Unexpected workflow error caught safely.", start_perf=start_perf, errors=["workflow_error"])
        return {**turn, "results": [failed_result(a, WORKFLOW_ERROR_ANSWER, "workflow_error") for a in chosen]}


def run_turn(
    graph: CompiledStateGraph,
    query: str,
    thread_id: str,
    portfolio: dict | None = None,
    profile: UserProfile | None = None,
    on_progress: Progress | None = None,
    on_draft: Draft | None = None,
) -> TurnResult:
    """Execute one conversational turn. Never raises to the UI. ``on_progress`` is passed each graph node's
    name as it starts; turns stopped before the graph never call it. ``on_draft`` is passed each piece of
    a specialist's answer as the model writes it: a raw draft, for the UI to guard and show until the turn ends."""
    start_perf = time.perf_counter()
    request_id = uuid.uuid4().hex[:12]

    try:
        settings = get_settings()
        name = profile_name(profile)
        shown, private = redact_private((query or "").strip())
        cleaned = hide_name(shown, name)   # the user sees ``shown``; everything from here on sees ``cleaned``
        if not cleaned:
            return _rejected_turn(
                request_id=request_id,
                thread_id=thread_id,
                answer=EMPTY_QUERY_ANSWER,
                reason="Empty or whitespace-only query handled before routing.",
                start_perf=start_perf,
            )

        if len(cleaned) > settings.max_query_chars:
            return _rejected_turn(
                request_id=request_id,
                thread_id=thread_id,
                answer=(
                    f"That message is a bit long ({len(cleaned):,} characters). "
                    f"Please shorten it to {settings.max_query_chars:,} characters or fewer so I can focus on one question at a time."
                ),
                reason="Query exceeded router.max_query_chars.",
                start_perf=start_perf,
            )

        if too_many(thread_id):
            return _rejected_turn(
                request_id=request_id,
                thread_id=thread_id,
                answer=TOO_MANY_ANSWER,
                reason="Too many messages in one minute.",
                start_perf=start_perf,
            )

        stopped = safety_check(cleaned)
        if stopped:
            return _rejected_turn(
                request_id=request_id,
                thread_id=thread_id,
                answer=stopped,
                reason="The safety check answered this message.",   # never which kind: that's sensitive
                start_perf=start_perf,
            )

        if is_prompt_injection(cleaned):
            return _rejected_turn(
                request_id=request_id,
                thread_id=thread_id,
                answer=INJECTION_ANSWER,
                reason="Prompt-injection pattern blocked before routing.",
                start_perf=start_perf,
            )

        if is_badly_formed(cleaned):
            return _rejected_turn(
                request_id=request_id,
                thread_id=thread_id,
                answer=BADLY_FORMED_ANSWER,
                reason="Non-actionable or malformed input handled before routing.",
                start_perf=start_perf,
            )

        payload: dict[str, Any] = {
            "user_query": cleaned,
            "request_id": request_id,
            "request": None,
        }
        if portfolio is not None:
            payload["portfolio"] = portfolio
        if profile is not None:
            payload.update(_profile_updates(graph, thread_id, profile))

        with _own_data(graph, thread_id, portfolio):
            config = _config(thread_id, start_perf, on_progress,
                             trace={"source": "chat", "request_id": request_id, "name": name}, on_draft=on_draft)
            with observability.traced(config), drafting_turn(on_draft is not None):
                state = graph.invoke(payload, config=config)
        turn = _finished(state, name)
        if private:
            turn = {**turn, "answer": f"{PRIVATE_NOTE}\n\n{turn['answer']}"}
        return {**turn, "question": shown}
    except Exception as exc:  # noqa: BLE001  (the UI always gets a friendly answer)
        log_event(
            "workflow_error",
            level="ERROR",
            request_id=request_id,
            thread_id=thread_id,
            error="workflow_error",
            exception=type(exc).__name__,
        )
        return _rejected_turn(
            request_id=request_id,
            thread_id=thread_id,
            answer=WORKFLOW_ERROR_ANSWER,
            reason="Unexpected workflow error caught safely.",
            start_perf=start_perf,
            errors=["workflow_error"],
        )
