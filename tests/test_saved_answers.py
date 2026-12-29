"""Run modes, saved LLM answers and captured headlines. Nothing here calls a real service."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration
from langchain_openai import ChatOpenAI
from streamlit.testing.v1 import AppTest

from src.agents.goals import GoalParams
from src.agents.news import HoldingsNewsAgent, NewsAgent, ticker_query
from src.core import saved_answers
from src.core.base_agent import LLMUnavailable, get_llm
from src.core.config import ConfigError, get_settings, load_settings
from src.data import build_news_snapshot, build_saved_answers, news_api
from src.workflow import guards


@pytest.fixture
def mode(monkeypatch):
    def use(name, key=""):
        monkeypatch.setenv("RUN_MODE", name)
        monkeypatch.setenv("OPENAI_API_KEY", key)
        get_settings.cache_clear()
    return use


@pytest.fixture
def calls(monkeypatch):
    """Stands in for OpenAI: counts the calls that would have been paid for."""
    made = []

    def reply(self, messages, stop=None, run_manager=None, **kwargs):
        made.append(messages)
        extra = {"parsed": GoalParams(target=50000, years=5)} if "response_format" in kwargs else {}
        message = AIMessage(content=f"answer {len(made)}", additional_kwargs=extra,
                            usage_metadata={"input_tokens": 9, "output_tokens": 4, "total_tokens": 13})
        from langchain_core.outputs import ChatResult
        return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(ChatOpenAI, "_generate", reply)
    nothing_flagged = SimpleNamespace(results=[SimpleNamespace(categories=SimpleNamespace())])   # the free safety check
    monkeypatch.setattr(guards, "_client", lambda key, timeout: SimpleNamespace(
        moderations=SimpleNamespace(create=lambda **kwargs: nothing_flagged)))
    return made


# --------------------------------------------------------------------------- the setting


def test_run_mode_default_yaml_environment_and_error(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("run_mode: offline\n", encoding="utf-8")
    assert load_settings({}, tmp_path / "none.yaml", None).run_mode == "live"
    assert load_settings({}, path, None).run_mode == "offline"
    assert load_settings({"RUN_MODE": "Saved"}, path, None).run_mode == "saved"
    with pytest.raises(ConfigError, match="RUN_MODE must be one of live, saved, offline"):
        load_settings({"RUN_MODE": "sometimes"}, path, None)


@pytest.mark.parametrize("name", ["saved", "offline"])
def test_saved_and_offline_never_use_live_data(tmp_path, name):
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  mode: live\n  sources:\n    market: live\n", encoding="utf-8")
    s = load_settings({"RUN_MODE": name, "DATA_MODE": "live"}, path, None)
    assert s.source_mode("market") == s.source_mode("news") == s.data_mode == "mock"


# --------------------------------------------------------------------------- saved answers


def test_saved_mode_pays_once_for_a_prompt_and_reports_no_tokens_the_second_time(mode, calls):
    mode("saved", key="sk-test")
    first, second = get_llm().invoke("What is an ETF?"), get_llm().invoke("What is an ETF?")
    assert len(calls) == 1 and first.content == second.content == "answer 1"
    assert first.usage_metadata["output_tokens"] == 4 and not second.usage_metadata.get("output_tokens")
    get_llm().invoke("What is a bond?")            # another prompt
    get_llm(temperature=0.9).invoke("What is an ETF?")   # another temperature
    assert len(calls) == 3


def test_live_mode_neither_saves_nor_reuses(mode, calls):
    mode("live", key="sk-test")
    get_llm().invoke("Hi"), get_llm().invoke("Hi")
    assert len(calls) == 2 and not list(saved_answers.LOCAL_DIR.glob("*"))


def test_offline_mode_answers_from_saved_files_without_a_key_and_never_calls(mode, calls):
    mode("saved", key="sk-test")
    get_llm().invoke("Hi")
    mode("offline", key="sk-test")
    assert get_llm().openai_api_key.get_secret_value() != "sk-test"
    mode("offline")
    assert get_llm().invoke("Hi").content == "answer 1"
    with pytest.raises(LLMUnavailable):
        get_llm().invoke("Something new")
    assert len(calls) == 1


def test_structured_answers_are_saved_and_read_back_as_the_same_type(mode, calls):
    mode("saved", key="sk-test")
    ask = lambda: get_llm(temperature=0).with_structured_output(GoalParams, include_raw=True).invoke("$50,000 in 5 years")  # noqa: E731
    assert ask()["parsed"] == ask()["parsed"] == GoalParams(target=50000, years=5)
    assert len(calls) == 1


def test_files_hold_no_prompt_and_go_to_the_folder_git_ignores(mode, calls):
    mode("saved", key="sk-test")
    get_llm().invoke([HumanMessage(content="My name is Zelda")])
    files = list(saved_answers.LOCAL_DIR.glob("*.json"))
    assert len(files) == 1 and not list(saved_answers.COMMITTED_DIR.glob("*"))
    assert "Zelda" not in files[0].read_text(encoding="utf-8")


def test_a_broken_file_counts_as_nothing_saved(mode, calls):
    mode("saved", key="sk-test")
    get_llm().invoke("Hi")
    next(saved_answers.LOCAL_DIR.glob("*.json")).write_text("{", encoding="utf-8")
    assert get_llm().invoke("Hi").content == "answer 2"


def test_the_committed_answers_are_well_formed_and_hold_no_secrets():
    folder = saved_answers.REPO_ROOT / "src" / "data" / "saved_responses"
    files = list(folder.glob("*.json"))
    assert files
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        assert set(data) == {"saved_at", "model", "content", "parsed"} and data["content"].strip()
        assert "sk-" not in data["content"]


# --------------------------------------------------------------------------- captured headlines


def item(title, n=1):
    return {"title": title, "url": f"https://example.com/{n}", "source": "example.com", "published": "2026-12-18", "snippet": "Text."}


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    path = tmp_path / "news_snapshot.json"
    path.write_text(json.dumps({"kind": "snapshot", "as_of": "2026-12-20T10:00:00+00:00", "searches": {
        "general": [item("Markets were quiet")], news_api.search_key(ticker_query("AAPL")): [item("Apple opens a store", 2)],
    }}), encoding="utf-8")
    monkeypatch.setattr(news_api, "NEWS_SNAPSHOT_PATH", path)
    news_api.reset_news_client()
    return path


def test_offline_news_finds_the_tickers_headlines_and_says_they_are_saved(snapshot):
    state = {"user_query": "Any AAPL news?", "route": {"agents": ["news"], "tickers": ["AAPL"]}}
    result = NewsAgent()(state)["agent_results"][0]
    assert "saved headlines, not live news" in result["content"] and "Apple opens a store" in result["content"]
    assert result["freshness"]["provider"] == "snapshot"
    held = HoldingsNewsAgent()({"route": {"agents": ["news"], "tickers": ["AAPL"]}})["agent_results"][0]
    assert held["content"].startswith("**These are saved headlines")


def test_a_general_question_gets_general_headlines_but_an_uncaptured_ticker_gets_none(snapshot):
    assert news_api.search_news("What moved markets?")["items"][0]["title"] == "Markets were quiet"
    assert news_api.search_news(ticker_query("KO"), days=7)["items"] == []


def test_when_the_live_search_fails_an_uncaptured_ticker_gets_the_educational_pages(snapshot, monkeypatch):
    monkeypatch.setenv("DATA_MODE", "live")
    get_settings.cache_clear()
    news_api.reset_news_client()                       # live mode, and no Tavily key
    assert news_api.search_news("What moved markets?")["freshness"]["provider"] == "snapshot"
    assert news_api.search_news(ticker_query("KO"), days=7)["freshness"]["provider"] == "sample_data"


def test_the_captured_file_is_well_formed():
    path = news_api.SAMPLE_NEWS_PATH.with_name("news_snapshot.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["kind"] == "snapshot" and data["searches"]["general"]
    assert len(data["searches"]) >= build_news_snapshot.MIN_SHARE * (len(build_news_snapshot.TICKERS) + 1)
    for items in data["searches"].values():
        assert len(news_api.clean_items(items, 20)) == len(items)
        assert all(len(i["snippet"]) <= build_news_snapshot.SNIPPET_CHARS for i in items)


def test_capturing_keeps_the_better_result_and_never_replaces_a_good_file_after_failures(tmp_path, capsys):
    wanted = {"general": ("q", 3), "a": ("qa", 7)}
    made, failed = build_news_snapshot.build(lambda q, d: [item("New")] if q == "q" else [], wanted, {"a": [item("Old")]})
    assert made["searches"]["general"][0]["title"] == "New" and made["searches"]["a"][0]["title"] == "Old" and not failed

    class Down:
        def _tavily(self, *a):
            raise news_api._SourceFailed("error")

    out = tmp_path / "x.json"
    assert build_news_snapshot.main(["--out", str(out)], client=Down()) == 1 and not out.exists()
    assert "nothing was written" in capsys.readouterr().err
    assert build_news_snapshot.main(["--count"]) == 0 and "26 Tavily searches" in capsys.readouterr().out


# --------------------------------------------------------------------------- the whole app


def test_the_builder_saves_each_prompt_once_and_deletes_files_no_prompt_uses(mode, calls, capsys):
    mode("saved", key="sk-test")
    folder = saved_answers.COMMITTED_DIR
    (folder / "old.json").write_text("{}", encoding="utf-8")
    assert build_saved_answers.main() == 0
    files = {p.name for p in folder.glob("*.json")}
    assert files and "old.json" not in files and not list(saved_answers.LOCAL_DIR.glob("*"))
    made = len(calls)
    assert build_saved_answers.main() == 0 and len(calls) == made
    assert "0 new LLM calls" in capsys.readouterr().out
    mode("saved")
    assert build_saved_answers.main() == 1          # no key


@pytest.mark.parametrize("name, says", [("live", None), ("saved", "Saved data mode"), ("offline", "Offline mode")])
def test_the_sidebar_says_when_the_app_is_not_live(mode, name, says):
    mode(name)
    at = AppTest.from_file("../src/web_app/app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert [says in i.value for i in at.sidebar.info] == ([True] if says else [])
