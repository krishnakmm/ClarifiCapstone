"""Performance tests against the budgets in ``config.yaml`` ``perf``. Run with ``pytest -m perf``.

They're left out of normal runs, like ``live`` tests, because timings taken under coverage or on a busy machine
aren't meaningful. Offline (the default): the knowledge-base search with the fake embedder, and whole Chat turns
through ``run_turn`` with keyword routing and mock data, so the figures are ClariFi's own overhead, without the LLM
or the network. ``pytest -m "perf and live"`` times the real embedding model too (no key, no cost).
"""
from __future__ import annotations

import pytest

from src.agents.portfolio import load_sample
from src.core.config import get_settings
from src.rag import retriever
from src.workflow.workflow import build_graph, run_turn
from tests.perf.perf_utils import measure, throughput

pytestmark = pytest.mark.perf

# One question per specialist, each routed by keywords without the LLM.
TURNS = {
    "finance_qa": "What is an ETF?",
    "tax_qa": "How does a Roth IRA work?",
    "market": "What is AAPL trading at?",
    "news": "Any market news today?",
    "goals": "I want $50,000 in 5 years",
    "portfolio": "How diversified is my portfolio?",
}


def test_a_knowledge_base_search_is_within_budget():
    s = get_settings()
    search = retriever.get_retriever().search
    for name, call in {"search": lambda: search("How are dividends taxed?"),
                       "search, one category": lambda: search("What is an index fund?", category="ETFs & Mutual Funds")}.items():
        timing = measure(name, call, s.perf_iterations, budget=s.perf_search_p95_ms)
        assert timing.ok, timing.line()


@pytest.mark.parametrize("agent", list(TURNS))
def test_a_chat_turn_is_within_budget(agent):
    s, graph = get_settings(), build_graph()
    portfolio = load_sample("balanced") if agent == "portfolio" else None
    counter = iter(range(10_000))

    def turn():
        result = run_turn(graph, TURNS[agent], f"perf-{agent}-{next(counter)}", portfolio=portfolio)
        assert result["agents"] == [agent], result["agents"]

    timing = measure(f"turn: {agent}", turn, s.perf_iterations, budget=s.perf_turn_p95_ms)
    assert timing.ok, timing.line()


def test_turns_side_by_side_all_finish():
    s, graph = get_settings(), build_graph()
    questions = list(TURNS.values())

    def turn(i: int) -> bool:
        result = run_turn(graph, questions[i % len(questions)], f"perf-parallel-{i}",
                          portfolio=load_sample("balanced"))
        return bool(result["disclaimer"]) and not result["trace"].get("errors")

    result = throughput("turns side by side", turn, s.perf_iterations, s.perf_workers)
    assert result.ok, result.line()


@pytest.mark.live
def test_the_real_embedding_model_searches_within_budget():
    """The real model (ONNX when onnxruntime is installed) and the index in ``rag.index_dir``; build it first with
    ``python -m src.rag.ingest``."""
    s = get_settings()
    real = retriever.Retriever(s)
    timing = measure("search, real model", lambda: real.search("How are dividends taxed?"), s.perf_iterations,
                     budget=s.perf_search_p95_ms)
    assert timing.ok, timing.line()
