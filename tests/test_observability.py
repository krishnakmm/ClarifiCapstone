"""LangSmith tracing and the cost per turn: ``src/workflow/observability.py``.

The rules under test: tracing happens only when ``LANGSMITH_API_KEY`` is set; without it, or when LangSmith fails,
the app works the same; what is sent is masked, and a turn with the user's own portfolio sends metadata only; and
LangChain's own, unmasked tracing stays off even when ``LANGSMITH_TRACING`` is set.
LangSmith's real client is used, with the one method that sends replaced, so nothing leaves the machine.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

from src.agents.portfolio import load_sample
from src.core import logger
from src.core.config import ConfigError, get_settings, load_settings, startup_summary
from src.core.logger import log_event
from src.web_app import metrics
from src.web_app.profile_tab import SAMPLE_PROFILE
from src.workflow import observability as obs
from src.workflow.workflow import _config, build_graph, resume_turn, run_button, run_turn

FAKE_KEY = "lsv2_pt_test_FAKE0123456789abcdef"


def _settings(tmp_path: Path, yaml_text: str = "", **environ: str):
    path = tmp_path / "config.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return load_settings(environ=environ, config_path=path, env_file=None)


def _log_records() -> list[dict]:
    path = logger.FILE_OVERRIDE
    if path is None or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture
def sent(monkeypatch):
    """Turn tracing on with a fake key, and collect what LangSmith would send instead of sending it."""
    from langsmith import Client
    from langsmith.utils import LangSmithConnectionError

    parts: list[bytes] = []

    def capture(self, acc, **kwargs):
        for _, part in acc.parts:
            body = part[1] if isinstance(part, tuple) else part
            parts.append(body if isinstance(body, bytes) else str(body).encode())

    def offline(self, *args, **kwargs):   # the client's other calls, such as /info
        raise LangSmithConnectionError("offline test")

    monkeypatch.setattr(Client, "_send_multipart_req", capture)
    monkeypatch.setattr(Client, "request_with_retries", offline)
    monkeypatch.setenv("LANGSMITH_API_KEY", FAKE_KEY)
    # A client keeps the address it was made with; its background thread can still send after this test's
    # replacements are undone, so point it at a closed local port, never at LangSmith itself.
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    obs._client.cache_clear()
    get_settings.cache_clear()
    yield parts
    getattr(obs._client, "cache_clear", lambda: None)()   # a test may have replaced it; monkeypatch puts it back later


def _flush(parts: list[bytes], *, hidden: bool = False, name: str = "") -> bytes:
    obs._client(FAKE_KEY, hidden, name).flush()   # the cached client this turn used
    return b"".join(parts)


# --------------------------------------------------------------------------- settings


def test_tracing_settings_have_defaults_and_read_config_yaml_and_the_environment(tmp_path):
    s = _settings(tmp_path)
    assert (s.langsmith_api_key, s.langsmith_project, s.trace_sample_rate, s.trace_run_modes) == ("", "clarifi", 1.0, ("live",))
    assert dict(s.token_prices) == {}
    s = _settings(tmp_path, "observability:\n  langsmith_project: demo\n  sample_rate: 0.25\n  run_modes: [live, saved]\n"
                            "  prices_per_million_tokens:\n    gpt-4o-mini: {input: 0.15, output: 0.6}\n")
    assert (s.langsmith_project, s.trace_sample_rate, s.trace_run_modes) == ("demo", 0.25, ("live", "saved"))
    assert dict(s.token_prices["gpt-4o-mini"]) == {"input": 0.15, "output": 0.6}
    s = _settings(tmp_path, "observability:\n  langsmith_project: demo\n", LANGSMITH_PROJECT="from-env",
                  LANGSMITH_API_KEY=FAKE_KEY)
    assert s.langsmith_project == "from-env" and s.langsmith_api_key == FAKE_KEY


def test_the_langsmith_key_is_a_secret(tmp_path):
    s = _settings(tmp_path, LANGSMITH_API_KEY=FAKE_KEY)
    assert FAKE_KEY not in repr(s) and FAKE_KEY in s.secret_values()
    assert startup_summary(s)["langsmith_tracing"] is True and FAKE_KEY not in json.dumps(startup_summary(s))


def test_the_key_is_redacted_from_the_log(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", FAKE_KEY)
    get_settings.cache_clear()
    log_event("probe", detail=f"the key is {FAKE_KEY}")
    line = [r for r in _log_records() if r["event"] == "probe"][-1]
    assert FAKE_KEY not in json.dumps(line) and "[REDACTED]" in line["detail"]


@pytest.mark.parametrize("yaml_text, message", [
    ("observability:\n  sample_rate: 1.5\n", "observability.sample_rate must be <= 1"),
    ("observability:\n  sample_rate: -0.1\n", "observability.sample_rate must be >= 0"),
    ("observability:\n  run_modes: [live, sometimes]\n", "observability.run_modes must be a list of run modes"),
    ("observability:\n  run_modes: live\n", "observability.run_modes must be a list of run modes"),
    ("observability:\n  langsmith_project: ''\n", "observability.langsmith_project must be a non-empty string"),
    ("observability:\n  prices_per_million_tokens: 3\n", "observability.prices_per_million_tokens must be a mapping"),
    ("observability:\n  prices_per_million_tokens:\n    gpt-4o-mini: {input: 1}\n", "must have input and output"),
    ("observability:\n  prices_per_million_tokens:\n    gpt-4o-mini: {input: -1, output: 1}\n",
     "observability.prices_per_million_tokens.gpt-4o-mini.input must be >= 0"),
])
def test_invalid_tracing_settings_name_the_setting(tmp_path, yaml_text, message):
    with pytest.raises(ConfigError, match=message.replace(".", r"\.").replace("[", r"\[")):
        _settings(tmp_path, yaml_text)


def test_no_prices_at_all_is_allowed(tmp_path):
    assert dict(_settings(tmp_path, "observability:\n  prices_per_million_tokens:\n").token_prices) == {}


# --------------------------------------------------------------------------- masking


def test_mask_takes_out_amounts_private_numbers_and_the_name():
    data = {"user_query": "Alex here. My SSN is 123-45-6789; I have $40,000 and 2,500 dollars, card 4111 1111 1111 1111",
            "nested": [{"text": "ALEX wants $1.5 million"}], "price": 190.1, "flag": True, "count": 3}
    out = obs.mask(data, "Alex")
    text = json.dumps(out)
    for leak in ("123-45-6789", "40,000", "2,500", "4111", "1.5 million", "Alex", "ALEX"):
        assert leak not in text
    assert out["user_query"].startswith("{{name}} here.") and text.count(obs.AMOUNT) == 3
    assert (out["price"], out["flag"], out["count"]) == (190.1, True, 3)   # public figures and other numbers stay


def test_mask_hides_the_users_money_in_figures_but_keeps_tickers_and_weights():
    portfolio = {"holdings": [{"ticker": "VTI", "quantity": 80, "price": 320.0, "weight_pct": 33.3}],
                 "total_value": 25600.0, "goals": [{"name": "Emergency fund", "target": 10000.0, "years": 2.0}]}
    out = obs.mask(portfolio)
    assert out["holdings"][0] == {"ticker": "VTI", "quantity": obs.AMOUNT, "price": 320.0, "weight_pct": 33.3}
    assert out["total_value"] == obs.AMOUNT and out["goals"][0]["target"] == obs.AMOUNT and out["goals"][0]["years"] == 2.0


def test_mask_reads_messages_and_other_objects_as_text():
    out = obs.mask({"messages": [HumanMessage(content="I saved $900")], "when": {1, 2}, "other": object()})
    assert out["messages"] == [{"type": "human", "content": f"I saved {obs.AMOUNT}"}]
    assert sorted(out["when"]) == [1, 2] and out["other"].startswith("<object object")


def test_mask_reads_a_model_by_its_fields():
    from pydantic import BaseModel

    class Route(BaseModel):
        reason: str
        target: float

    out = obs.mask({"route": Route(reason="Save $5,000 by June", target=5000.0)})
    assert out["route"] == {"reason": f"Save {obs.AMOUNT} by June", "target": obs.AMOUNT}


def test_without_langsmiths_error_type_setup_errors_are_still_caught(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "langsmith.utils", None)   # importing it now raises ImportError
    assert obs._errors() == (ImportError, OSError, ValueError, TypeError)


def test_a_short_or_missing_name_isnt_masked():
    assert obs.mask({"q": "I am A, ask me"}, "A") == {"q": "I am A, ask me"}
    assert obs.mask({"q": "Hello"}, "") == {"q": "Hello"}


def test_what_cant_be_checked_isnt_sent():
    looped: dict = {}
    looped["self"] = looped
    assert obs.mask(looped) == obs.MASK_FAILED
    record = [r for r in _log_records() if r["event"] == "tracing_mask_failed"][-1]
    assert record["level"] == "WARNING" and record["error"] == "tracing_mask_failed"


# --------------------------------------------------------------------------- when there's a tracer


def test_no_key_means_no_tracer_and_the_graph_config_is_unchanged():
    assert obs.tracer(source="chat", request_id="r1", thread_id="t1") is None
    assert _config("t1", 0.0, None, trace={"source": "chat", "request_id": "r1", "name": ""}) == \
        {"configurable": {"thread_id": "t1", "start_perf": 0.0}}


def test_a_run_mode_that_isnt_traced_gets_no_tracer(tmp_path):
    s = _settings(tmp_path, LANGSMITH_API_KEY=FAKE_KEY, RUN_MODE="saved")
    assert obs.tracer(source="chat", request_id="r1", thread_id="t1", settings=s) is None


def test_sampling_decides_which_runs_are_traced(tmp_path, sent):
    s = _settings(tmp_path, "observability:\n  sample_rate: 0.5\n", LANGSMITH_API_KEY=FAKE_KEY)
    assert obs.tracer(source="chat", request_id="r1", thread_id="t1", settings=s, chance=lambda: 0.7) is None
    assert obs.tracer(source="chat", request_id="r1", thread_id="t1", settings=s, chance=lambda: 0.3) is not None
    off = _settings(tmp_path, "observability:\n  sample_rate: 0\n", LANGSMITH_API_KEY=FAKE_KEY)
    assert obs.tracer(source="chat", request_id="r1", thread_id="t1", settings=off, chance=lambda: 0.0) is None


def test_a_traced_run_gets_its_name_tags_and_metadata(sent):
    handler, extra = obs.tracer(source="market_update", request_id="r9", thread_id="t9")
    assert type(handler).__name__ == "LangChainTracer" and handler.project_name == "clarifi"
    assert extra == {"run_name": "ClariFi turn", "tags": ["clarifi", "market_update", "live"],
                     "metadata": {"request_id": "r9", "thread_id": "t9", "source": "market_update", "run_mode": "live",
                                  "model": "gpt-4o-mini", "own_portfolio": False}}
    config = _config("t9", 0.0, print, trace={"source": "market_update", "request_id": "r9", "name": ""})
    assert len(config["callbacks"]) == 2 and config["run_name"] == "ClariFi turn"


def test_if_langsmith_cant_be_set_up_the_turn_runs_untraced(monkeypatch, sent):
    def broken(*args):
        raise ValueError("bad settings")

    monkeypatch.setattr(obs, "_client", broken)
    assert obs.tracer(source="chat", request_id="r1", thread_id="t1") is None
    record = [r for r in _log_records() if r["event"] == "tracing_unavailable"][-1]
    assert record["level"] == "WARNING" and record["exception"] == "ValueError" and FAKE_KEY not in json.dumps(record)
    turn = run_turn(build_graph(), "What is AAPL trading at?", "broken-1")
    assert turn["agents"] == ["market"] and turn["disclaimer"]


def test_a_failed_send_is_logged_and_never_reaches_the_turn(monkeypatch, sent):
    from langsmith import Client
    from langsmith.utils import LangSmithConnectionError

    def down(self, acc, **kwargs):
        raise LangSmithConnectionError("LangSmith is down")

    monkeypatch.setattr(Client, "_send_multipart_req", down)
    turn = run_turn(build_graph(), "What is AAPL trading at?", "down-1")
    _flush(sent)
    assert turn["agents"] == ["market"] and turn["disclaimer"] and not sent
    records = [r for r in _log_records() if r["event"] == "tracing_send_failed"]
    assert records and records[-1]["level"] == "WARNING" and FAKE_KEY not in json.dumps(records)


# --------------------------------------------------------------------------- through the graph


def test_the_same_question_gets_the_same_answer_with_and_without_tracing(monkeypatch, sent):
    traced = run_turn(build_graph(), "What is AAPL trading at?", "same-1")
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    get_settings.cache_clear()
    untraced = run_turn(build_graph(), "What is AAPL trading at?", "same-2")
    assert (traced["answer"], traced["agents"], traced["disclaimer"]) == \
        (untraced["answer"], untraced["agents"], untraced["disclaimer"])


def test_a_chat_turn_is_traced_with_amounts_and_the_name_masked(sent):
    profile = {**SAMPLE_PROFILE, "name": "Zanele"}
    turn = run_turn(build_graph(), "Zanele here. My SSN is 123-45-6789. I want $40,000 for a house in 6 years",
                    "traced-1", profile=profile)
    assert turn["agents"] and turn["disclaimer"]
    blob = _flush(sent, name="Zanele")
    assert b"ClariFi turn" in blob and b"traced-1" in blob and b'"source":"chat"' in blob.replace(b" ", b"")
    for leak in (b"123-45-6789", b"40,000", b"Zanele", FAKE_KEY.encode()):
        assert leak not in blob
    assert obs.AMOUNT.encode() in blob


def test_a_button_is_traced_under_its_own_name(sent):
    turn = run_button(build_graph(), "recent_news", "traced-2", query="Recent news about AAPL", tickers=["AAPL"])
    assert turn["agents"] == ["news"]
    blob = _flush(sent)
    assert b"recent_news" in blob and b"traced-2" in blob


def test_a_turn_with_the_users_own_portfolio_sends_metadata_only(sent):
    graph = build_graph()
    own = {**load_sample("balanced"), "source": "manual", "name": "My portfolio"}
    first = run_turn(graph, "How diversified is my portfolio?", "own-1", portfolio=own)
    assert first.get("approval")
    turn = resume_turn(graph, True, "own-1")
    assert turn["agents"] == ["portfolio"] and turn["disclaimer"]
    blob = _flush(sent, hidden=True)
    assert b"own-1" in blob and b'"own_portfolio":true' in blob.replace(b" ", b"")
    for leak in (b"diversified", b"VTI", b"My portfolio", b"holdings"):
        assert leak not in blob
    assert b"only metadata is sent" in blob


# --------------------------------------------------------------------------- LangChain's own tracing stays off


def _automatic_sends(sent: list[bytes], run) -> bytes:
    """What LangChain's own tracer, with LangSmith's default client, sends while ``run`` runs."""
    from langchain_core.tracers.langchain import get_client, wait_for_all_tracers

    getattr(get_client, "cache_clear", lambda: None)()
    sent.clear()
    run()
    wait_for_all_tracers()
    get_client().flush()
    return b"".join(sent)


def test_a_stray_langsmith_tracing_variable_never_sends_runs_unmasked(monkeypatch, sent):
    import langsmith
    from langchain_core.runnables import RunnableLambda

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    leaky = RunnableLambda(lambda text: text + " SSN 123-45-6789")
    try:
        langsmith.configure(enabled=None)                         # without the block, the variable traces it all
        assert b"123-45-6789" in _automatic_sends(sent, lambda: leaky.invoke("hello"))
    finally:
        obs.block_automatic_tracing()
    assert _automatic_sends(sent, lambda: leaky.invoke("hello")) == b""
    monkeypatch.setattr(obs, "tracer", lambda **kwargs: None)     # a turn ClariFi doesn't trace
    blob = _automatic_sends(sent, lambda: run_turn(build_graph(), "My SSN is 123-45-6789. What is an ETF?", "stray-1"))
    assert blob == b""


def test_clarifis_tracer_still_sends_with_the_variable_set_and_from_another_thread(monkeypatch, sent):
    import threading

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    turns: list[dict] = []
    worker = threading.Thread(target=lambda: turns.append(run_turn(build_graph(), "What is AAPL trading at?", "thread-1")))
    worker.start()
    worker.join()
    assert turns[0]["agents"] == ["market"]
    turn = run_turn(build_graph(), "What is AAPL trading at?", "thread-2")      # and from this thread
    assert turn["agents"] == ["market"]
    blob = _flush(sent)
    assert b"thread-1" in blob and b"thread-2" in blob and blob.count(b"ClariFi turn") >= 2


def test_if_langchains_tracing_cant_be_switched_off_its_logged(monkeypatch):
    import langsmith

    def refuse(**kwargs):
        raise ValueError("can't configure")

    monkeypatch.setattr(langsmith, "configure", refuse)
    obs.block_automatic_tracing()
    record = [r for r in _log_records() if r["event"] == "tracing_block_failed"][-1]
    assert record["level"] == "WARNING" and record["exception"] == "ValueError"


def test_a_run_without_clarifis_tracer_isnt_wrapped():
    from contextlib import nullcontext

    assert isinstance(obs.traced({"configurable": {}}), nullcontext)
    assert isinstance(obs.traced({"callbacks": [object()]}), nullcontext)


# --------------------------------------------------------------------------- cost


def test_a_turn_is_priced_at_the_models_price(tmp_path):
    s = _settings(tmp_path, "observability:\n  prices_per_million_tokens:\n    gpt-4o-mini: {input: 0.15, output: 0.6}\n")
    assert obs.turn_cost(1_000, 200, s) == pytest.approx(0.00027)
    assert obs.turn_cost(0, 0, s) == 0.0
    assert obs.turn_cost(1_000, 200, _settings(tmp_path)) is None   # no price for the model: no cost


def test_every_turn_record_has_a_cost(monkeypatch):
    turn = run_turn(build_graph(), "What is AAPL trading at?", "cost-1")
    assert turn["trace"]["cost_usd"] == obs.turn_cost(turn["trace"]["input_tokens"], turn["trace"]["output_tokens"])
    assert run_turn(build_graph(), "", "cost-2")["trace"]["cost_usd"] == 0.0     # stopped before the graph
    assert [r for r in _log_records() if r["event"] == "turn" and r.get("request_id") == turn["trace"]["request_id"]][-1][
        "cost_usd"] == turn["trace"]["cost_usd"]


def test_the_metrics_view_totals_the_priced_turns():
    when = "2026-12-22T10:00:00+00:00"
    records, _ = [], 0
    for cost in (0.0003, 0.0001, None):
        records.append({"event": "turn", "ts": when, "agents": ["market"], "router": "llm", "latency_ms": 900,
                        "input_tokens": 100, "output_tokens": 20, "cost_usd": cost, "errors": [], "request_id": "x"})
    records.append({"event": "turn", "ts": when, "agents": [], "router": "guard"})   # an older record, without cost
    turns = metrics.turns_frame([{**r, "_time": metrics._local_time(r["ts"])} for r in records])
    summary = metrics.summarize_turns(turns)
    assert summary["cost_usd"] == pytest.approx(0.0004) and summary["unpriced_turns"] == 2
    assert metrics.summarize_turns(turns.iloc[2:])["cost_usd"] is None
    assert metrics.summarize_turns(turns.iloc[0:0])["cost_usd"] is None
    assert (metrics.format_cost(None), metrics.format_cost(0.0004), metrics.format_cost(12.5)) == ("—", "$0.0004", "$12.50")


def test_the_trace_panel_says_unknown_when_a_turn_has_no_price():
    from src.web_app.components import format_cost

    assert (format_cost(None), format_cost(True), format_cost(0.00027), format_cost(3)) == \
        ("unknown", "unknown", "$0.0003", "$3.00")
