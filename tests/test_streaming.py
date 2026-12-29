"""Streaming answers in Chat.

What's under test: only answer-writing calls stream, and only during a drafting turn; each piece reaches the UI with
its specialist; what Chat shows passes the output guard's check one complete sentence at a time, with the name back
in; a second specialist ends the draft; and the final answer is the same with or without a draft.
"""
from __future__ import annotations

import re
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from streamlit.testing.v1 import AppTest

from src.agents import market as market_mod
from src.core import base_agent
from src.core.base_agent import drafting, drafting_turn
from src.core.config import get_settings
from src.web_app import app as app_mod
from src.workflow import synthesizer
from src.workflow.workflow import _DraftReporter, build_graph, run_turn

REPLY = "A stock price is what buyers last paid for one share. It changes all day as people trade. "


class StreamingFake(BaseChatModel):
    """A chat model that streams its reply word by word when made with ``streaming=True``, like ChatOpenAI."""

    reply: str = REPLY
    streaming: bool = False

    @property
    def _llm_type(self) -> str:
        return "streaming-fake"

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])

    def _stream(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any):
        for word in re.findall(r"\S+\s*", self.reply):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=word))
            if run_manager:
                run_manager.on_llm_new_token(word, chunk=chunk)
            yield chunk


@pytest.fixture
def streaming_market(monkeypatch):
    """The Market agent's LLM is the fake, streaming exactly when the real ``get_llm`` would."""
    made: list[StreamingFake] = []

    def fake_get_llm(temperature=None, timeout=None, *, draft=False):
        made.append(StreamingFake(streaming=draft and drafting.get()))
        return made[-1]

    monkeypatch.setattr(market_mod, "get_llm", fake_get_llm)
    return made


# --------------------------------------------------------------------------- what may be shown


def test_the_preview_shows_complete_sentences_only():
    assert synthesizer.preview("An ETF is a fund. It trades like a st") == "An ETF is a fund."
    assert synthesizer.preview("An ETF is") == ""
    assert synthesizer.preview("") == ""
    assert synthesizer.preview("First line\nsecond li") == "First line"


def test_the_preview_never_shows_advice_predictions_or_private_numbers():
    text = synthesizer.preview("An ETF holds many stocks. You should buy VOO now. The stock will rise next week. "
                               "My SSN is 123-45-6789. Fees matter.")
    assert text.startswith("An ETF holds many stocks.") and text.endswith("Fees matter.")
    for leak in ("buy VOO", "will rise", "123-45-6789"):   # the final answer's guard, applied early
        assert leak not in text


def test_the_preview_puts_the_name_back_or_drops_the_token():
    assert synthesizer.preview("Hi {{name}}, an ETF is a fund. ", "Zanele") == "Hi Zanele, an ETF is a fund."
    assert synthesizer.preview("Hi {{name}}, an ETF is a fund. ") == "Hi, an ETF is a fund."    # as the final answer does


def test_the_draft_view_follows_one_answer():
    view = app_mod.DraftView("Zanele")
    for piece in ("Hi {{name}}. ", "An ETF is a fund. It tra"):
        view.add("finance_qa", "run-1", piece)
    assert view.shown() == "Hi Zanele. An ETF is a fund."
    view.add("finance_qa", "run-2", "Second try. ")                   # the same specialist again: start over
    assert view.shown() == "Second try."
    view.add("market", "run-3", "Prices move. ")                      # a second specialist: the draft ends
    assert view.several and view.shown() == ""
    view.add("finance_qa", "run-2", "More. ")
    assert view.shown() == ""


# --------------------------------------------------------------------------- which calls stream


def test_only_an_answer_call_in_a_drafting_turn_streams(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    get_settings.cache_clear()
    assert not getattr(base_agent.get_llm(draft=True), "streaming", False)        # no draft wanted
    with drafting_turn(True):
        answer = base_agent.get_llm(draft=True)
        other = base_agent.get_llm(temperature=0)                                  # a rewrite or a check
    assert answer.streaming and answer.stream_usage                                # token counts still arrive
    assert not getattr(other, "streaming", False)
    assert drafting.get() is False
    monkeypatch.setenv("RUN_MODE", "saved")                                        # answers come from files
    get_settings.cache_clear()
    with drafting_turn(True):
        assert not getattr(base_agent.get_llm(draft=True), "streaming", False)
    get_settings.cache_clear()


def test_the_reporter_passes_on_only_a_specialists_tokens():
    seen: list[tuple[str, str, str]] = []
    reporter = _DraftReporter(lambda *piece: seen.append(piece))
    reporter.on_chat_model_start({}, [], run_id="r1", metadata={"langgraph_node": "route"})
    reporter.on_chat_model_start({}, [], run_id="r2", metadata={"langgraph_node": "market"})
    reporter.on_chat_model_start({}, [], run_id="r3")
    for run in ("r1", "r2", "r3", "unknown"):
        reporter.on_llm_new_token("word ", run_id=run)
    reporter.on_llm_new_token("", run_id="r2")
    assert seen == [("market", "r2", "word ")]

    def broken(*piece):
        raise RuntimeError("the UI is gone")

    _DraftReporter(broken).on_chat_model_start({}, [], run_id="r4", metadata={"langgraph_node": "news"})
    failing = _DraftReporter(broken)
    failing.on_chat_model_start({}, [], run_id="r4", metadata={"langgraph_node": "news"})
    failing.on_llm_new_token("x", run_id="r4")                                     # never raises


# --------------------------------------------------------------------------- through the graph


def test_a_chat_turn_streams_its_answer_with_the_specialists_name(streaming_market):
    pieces: list[tuple[str, str, str]] = []
    turn = run_turn(build_graph(), "What is AAPL trading at?", "stream-1", on_draft=lambda *p: pieces.append(p))
    assert turn["agents"] == ["market"] and turn["disclaimer"]
    assert streaming_market[-1].streaming
    assert {agent for agent, _, _ in pieces} == {"market"} and len({run for _, run, _ in pieces}) == 1
    assert "".join(piece for _, _, piece in pieces) == REPLY
    assert drafting.get() is False


def test_without_a_draft_nothing_streams_and_the_answer_is_the_same(streaming_market):
    drafted = run_turn(build_graph(), "What is AAPL trading at?", "stream-2", on_draft=lambda *p: None)
    plain = run_turn(build_graph(), "What is AAPL trading at?", "stream-3")
    assert not streaming_market[-1].streaming
    assert (drafted["answer"], drafted["agents"], drafted["disclaimer"]) == \
        (plain["answer"], plain["agents"], plain["disclaimer"])


def test_chat_shows_the_guarded_draft_while_the_answer_is_written(streaming_market, monkeypatch):
    previews: list[str] = []
    real = synthesizer.preview

    def spy(text: str, name: str = "") -> str:
        previews.append(text)
        return real(text, name)

    monkeypatch.setattr(synthesizer, "preview", spy)
    at = AppTest.from_file("../src/web_app/app.py", default_timeout=30)
    at.session_state["profile"], at.session_state["profile_saved"] = {**app_mod.default_profile(), "name": "Zanele"}, True
    at.run()
    at.chat_input[0].set_value("What is AAPL trading at?").run()
    assert not at.exception and streaming_market[-1].streaming
    assert previews and previews[-1] == REPLY                                       # every piece reached the draft
    assert at.session_state["chat_history"][-1]["turn"]["agents"] == ["market"]   # then the final answer replaced it
