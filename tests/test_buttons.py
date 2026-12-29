"""Buttons that run an agent use the same graph as Chat: orchestrator -> specialist -> synthesizer."""
from __future__ import annotations

import ast
import importlib
import pkgutil
from pathlib import Path

import pytest

import src.agents
from src.core import logger
from src.core.base_agent import BaseAgent
from src.workflow import workflow as workflow_mod
from src.workflow.workflow import BUTTONS, WORKFLOW_ERROR_ANSWER, Specialist, build_graph, run_button, run_turn

ROOT = Path(__file__).resolve().parents[1]


class Fake(BaseAgent):
    """Records the state it was given."""

    def __init__(self, name, label, **result):
        self.name, self.label, self.result, self.seen = name, label, result, []

    def handle(self, state):
        self.seen.append(dict(state))
        return {"content": f"{self.label} answer", "usage": {"input_tokens": 10, "output_tokens": 2}, **self.result}


@pytest.fixture
def fakes(monkeypatch):
    f = {"chat_" + n: Fake(n, "chat " + n) for n in ("finance_qa", "portfolio", "market", "goals", "news", "tax_qa")}
    f |= {"explain_portfolio": Fake("portfolio", "portfolio button"), "explain_plan": Fake("goals", "plan button"),
          "update_market": Fake("market", "market button"), "update_news": Fake("news", "news button")}
    monkeypatch.setattr(workflow_mod, "_agent_nodes", lambda: {
        "finance_qa": f["chat_finance_qa"], "tax_qa": f["chat_tax_qa"],
        "portfolio": Specialist(f["chat_portfolio"], explain_portfolio=f["explain_portfolio"]),
        "market": Specialist(f["chat_market"], market_update=f["update_market"]),
        "goals": Specialist(f["chat_goals"], explain_plan=f["explain_plan"]),
        "news": Specialist(f["chat_news"], market_update=f["update_news"]),
    })
    return f


def values(graph, thread="t"):
    return graph.get_state({"configurable": {"thread_id": thread}}).values


# --------------------------------------------------------------------------- nothing goes around the graph


def test_only_the_graph_may_use_an_agent():
    """The rule itself: outside src/agents, agent classes appear only in workflow.py."""
    for module in pkgutil.iter_modules(src.agents.__path__):
        importlib.import_module(f"src.agents.{module.name}")
    agents = {c.__name__ for c in BaseAgent.__subclasses__() if c.__module__.startswith("src.agents.")}
    assert {"PortfolioAnalyst", "HoldingsMarketAgent", "HoldingsNewsAgent", "NewsAgent", "GoalAnalyst"} <= agents
    outside = [p for p in (ROOT / "src").rglob("*.py")
               if p.parent.name != "agents" and p != ROOT / "src" / "workflow" / "workflow.py"]
    used = {f"{p.name}: {name}" for p in outside for node in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
            for name in [getattr(node, "id", None) or getattr(node, "attr", None)
                         or (getattr(node, "name", None) if isinstance(node, ast.alias) else None)] if name in agents}
    assert used == set()


def test_every_specialist_ends_in_the_synthesizer():
    edges = build_graph().get_graph().edges
    for name in ("finance_qa", "market", "goals", "news", "tax_qa", "out_of_scope"):
        assert [e.target for e in edges if e.source == name] == ["synthesizer"]
    assert {e.target for e in edges if e.source == "portfolio"} == {"synthesizer", "goals", "news"}   # or a hand-off first
    assert [e.source for e in edges if e.target == "__end__"] == ["synthesizer"]


# --------------------------------------------------------------------------- a button's turn


@pytest.mark.parametrize(("button", "ran"), [
    ("explain_portfolio", ["explain_portfolio"]), ("explain_plan", ["explain_plan"]),
    ("market_update", ["update_market", "update_news"]), ("recent_news", ["chat_news"]),
])
def test_each_button_runs_its_own_agents_and_never_the_classifier(fakes, monkeypatch, button, ran):
    monkeypatch.setattr(workflow_mod, "route_query", lambda state: pytest.fail("the classifier ran"))
    graph = build_graph()
    turn = run_button(graph, button, "t", query="Pressed", details={"goal": {"target": 5}}, tickers=["AAPL"])
    assert sorted(k for k, f in fakes.items() if f.seen) == sorted(ran)
    assert turn["agents"] == list(BUTTONS[button]) == [r["agent"] for r in turn["results"]]
    assert turn["disclaimer"] and turn["trace"]["router"] == "button" and turn["trace"]["input_tokens"] == 10 * len(ran)
    seen = fakes[ran[0]].seen[0]
    assert seen["goal"] == {"target": 5} and seen["route"]["tickers"] == ["AAPL"] and seen["user_query"] == "Pressed"


def test_a_button_joins_the_conversation_but_its_details_do_not(fakes):
    graph = build_graph()
    run_button(graph, "explain_plan", "t", query="Explain my plan", details={"goal": {"target": 5}})
    kept = values(graph)
    assert [m.content for m in kept["messages"]] == ["Explain my plan", "plan button answer"]
    assert not kept.get("request") and not kept.get("goal")   # Chat's own goal isn't replaced by the Goals tab's


def test_chat_after_a_button_uses_the_chat_agent_again(fakes):
    graph = build_graph()
    run_button(graph, "market_update", "t", query="Update", details={"holding_trends": []}, tickers=["AAPL"])
    turn = run_turn(graph, "What is AAPL trading at?", "t")
    assert turn["agents"] == ["market"] and turn["answer"] == "chat market answer"


def test_a_button_leaves_a_question_waiting_in_chat(fakes):
    fakes["chat_goals"].result = {"state_updates": {"pending_agent": "goals", "goal": {"target": 50000.0}}}
    graph = build_graph()
    run_turn(graph, "I want to save $50,000", "t")
    run_button(graph, "recent_news", "t", query="News?", tickers=["AAPL"])
    assert values(graph)["pending_agent"] == "goals" and values(graph)["goal"] == {"target": 50000.0}


def test_a_button_can_leave_out_a_specialist_but_not_add_one(fakes):
    turn = run_button(build_graph(), "market_update", "t", query="Update", agents=["news", "tax_qa"])
    assert turn["agents"] == ["news"] and not fakes["chat_tax_qa"].seen


def test_a_failed_graph_still_gives_a_result_for_every_agent(fakes):
    class Broken:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("secret detail")

    turn = run_button(Broken(), "market_update", "t", query="Update")
    assert [(r["agent"], r["content"], r["error"]) for r in turn["results"]] == [
        ("market", WORKFLOW_ERROR_ANSWER, "workflow_error"), ("news", WORKFLOW_ERROR_ANSWER, "workflow_error")]
    assert turn["disclaimer"] and "secret detail" not in logger.FILE_OVERRIDE.read_text(encoding="utf-8")


def test_a_goal_deleted_in_the_profile_is_forgotten_even_when_a_button_comes_first(fakes):
    goal = {"name": "Car", "target": 8000.0, "years": 2.0}
    profile = {"risk_tolerance": "balanced", "knowledge_level": "beginner", "source": "profile", "name": "Alex", "goals": [goal]}
    fakes["chat_goals"].result = {"state_updates": {"goal": dict(goal)}}
    graph = build_graph()
    run_turn(graph, "I want to save $8,000 for my Car goal in 2 years", "t", profile=profile)
    assert values(graph)["goal"]
    run_button(graph, "recent_news", "t", query="News?", tickers=["AAPL"], profile={**profile, "goals": []})
    assert values(graph)["goal"] is None
