"""The sidebar's key panel: keys typed for one browser session, never saved, logged or shown."""
from __future__ import annotations

import os
from dataclasses import replace

import pytest

from src.core.config import get_settings, session_keys
from src.web_app import keys_panel as kp
from tests.test_app import _new

TYPED = "sk-typed-only-for-this-session-1234567890"


def test_clean_key_trims_and_refuses_what_cannot_be_a_key_without_repeating_it():
    assert kp.clean_key("  sk-abc123  ") == "sk-abc123"
    assert kp.clean_key("") is None and kp.clean_key("   ") is None and kp.clean_key(None) is None
    for bad in ("sk abc", "sk-\tabc", "sk-\x00abc", "x" * (kp.MAX_KEY_CHARS + 1)):
        with pytest.raises(ValueError) as exc:
            kp.clean_key(bad)
        assert bad.strip() not in str(exc.value)


def test_key_source_says_where_each_key_comes_from():
    settings = replace(get_settings(), openai_api_key="sk-env", tavily_api_key="")
    assert kp.key_source("openai_api_key", {}, settings) == "app"
    assert kp.key_source("openai_api_key", {"openai_api_key": TYPED}, settings) == "session"
    assert kp.key_source("tavily_api_key", {}, settings) == "none"


def _sidebar_text(at) -> str:
    return " ".join(m.value for m in at.sidebar.markdown)


def _enter(at, **keys: str) -> None:
    for name, value in keys.items():
        at.text_input(key=f"session_key_{name}").input(value)
    next(b for b in at.button if b.label == "Use these keys").click().run()


def test_a_typed_key_is_used_for_this_session_only_and_never_shown_or_put_in_the_environment(tmp_path):
    at = _new(20)
    at.run()
    assert "**OpenAI** (answers, explanations and the safety check): :orange[not set]" in _sidebar_text(at)

    _enter(at, openai_api_key=f"  {TYPED} ")
    assert not at.exception
    assert at.session_state[kp.STATE_KEY] == {"openai_api_key": TYPED}
    assert ":green[your key, this session]" in _sidebar_text(at)
    shown = " ".join(e.value for kind in ("markdown", "caption", "error", "info") for e in getattr(at, kind))
    assert TYPED not in shown                                                # never shown again
    assert TYPED not in os.environ.values()
    assert dict(session_keys.get()) == {}                                    # this test's own context is untouched

    other = _new(20)                                                         # another visitor's session
    other.run()
    assert kp.STATE_KEY not in other.session_state and ":orange[not set]" in _sidebar_text(other)


def test_a_bad_key_changes_nothing_and_forget_clears_the_keys():
    at = _new(20)
    at.run()
    _enter(at, tavily_api_key="tvly-1234567890")
    _enter(at, openai_api_key="not a key")
    assert any("The OpenAI key has spaces or hidden characters in it. Nothing was changed." in e.value for e in at.error)
    assert at.session_state[kp.STATE_KEY] == {"tavily_api_key": "tvly-1234567890"}

    at.button(key="session_keys_forget").click().run()
    assert kp.STATE_KEY not in at.session_state and not at.exception


def test_a_chat_turn_uses_the_session_key_and_logs_never_contain_it(monkeypatch, tmp_path):
    """The key reaches the LLM client inside the turn (the graph runs in a worker thread with a copy of the
    context), and the turn's log lines don't contain it."""
    from src.core import base_agent, logger

    from src.workflow import guards

    seen: list[str] = []

    def fake_get_llm(*args, **kwargs):
        seen.append(get_settings().key("openai_api_key"))
        raise base_agent.LLMUnavailable("no network in tests")

    def fake_moderation_client(api_key: str, timeout: float):
        seen.append(api_key)
        raise RuntimeError("no network in tests")   # the safety check carries on, as when the service is down

    monkeypatch.setattr(guards, "_client", fake_moderation_client)

    monkeypatch.setattr(base_agent, "get_llm", fake_get_llm)
    for module in ("src.workflow.router", "src.agents.finance_qa"):
        monkeypatch.setattr(f"{module}.get_llm", fake_get_llm, raising=False)
    log_file = tmp_path / "clarifi.jsonl"
    monkeypatch.setattr(logger, "FILE_OVERRIDE", log_file)

    at = _new(20)
    at.run()
    _enter(at, openai_api_key=TYPED)
    at.chat_input[0].set_value("What is an ETF?").run()
    assert not at.exception and at.session_state["chat_history"][-1]["turn"]["agents"] == ["finance_qa"]
    assert len(seen) >= 2 and set(seen) == {TYPED}   # the safety check and the LLM both got the typed key
    assert TYPED not in (log_file.read_text(encoding="utf-8") if log_file.exists() else "")
