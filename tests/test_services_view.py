"""The Admin view's Services part (src/web_app/services_view.py): lanes of services with primary, skipped and
last-used badges, and average times from the log file.

The builders are tested on settings varied with ``dataclasses.replace`` and on hand-made log records; the view
through AppTest in tests/test_admin.py.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from src.core.config import get_settings
from src.data import market_api, news_api
from src.web_app import services_view as cv

ALL_KEYS = {"OPENAI_API_KEY": True, "GOOGLE_API_KEY": True, "ALPHA_VANTAGE_API_KEY": True, "TAVILY_API_KEY": True}
NO_KEYS = {k: False for k in ALL_KEYS}
LABELS = {"cache": "Cache (fresh)", "alpha_vantage": "Alpha Vantage", "tavily": "Tavily"}
NOW = datetime(2026, 12, 21, 10, 0, 0)


def settings(**changes):
    return replace(get_settings(), **changes)


def live(**changes):
    return settings(**{"run_mode": "live", "data_mode": "live", "data_sources": {"market": "live", "news": "live"},
                       **changes})


def boxes(lane):
    """{box key: (primary, skipped reason, last badge)}"""
    return {b["key"]: (b["primary"], b["skipped"], b["last"]) for b in lane["boxes"]}


@pytest.mark.parametrize("run_mode, kind, words", [
    ("live", "success", "Live: real API calls"),
    ("saved", "warning", "reused for the same prompt"),
    ("offline", "warning", "no LLM"),
])
def test_mode_line_says_what_the_run_mode_does(run_mode, kind, words):
    text, got = cv.mode_line(settings(run_mode=run_mode, data_mode="mock"))
    assert got == kind and words in text and "Data mode: mock" in text


def test_llm_is_available_with_either_key_but_never_offline():
    assert cv.llm_available(live(), {"GOOGLE_API_KEY": True})
    assert not cv.llm_available(live(), NO_KEYS)
    assert not cv.llm_available(settings(run_mode="offline"), ALL_KEYS)


def test_llm_lane_marks_openai_primary_and_gemini_its_fallback():
    lane = cv.llm_lane(live(model="gpt-4o-mini", fallback_model="gemini-x"), ALL_KEYS)
    assert [b["key"] for b in lane["boxes"]] == ["openai", "gemini", "plain"]
    assert boxes(lane)["openai"][0] and not boxes(lane)["gemini"][0]
    assert "gpt-4o-mini" in lane["boxes"][0]["lines"] and "gemini-x" in lane["boxes"][1]["lines"]
    assert lane["note"] == "Agents allowed to call it: all 6"


def test_llm_lane_without_an_openai_key_makes_gemini_primary_and_offline_skips_both():
    lane = cv.llm_lane(live(live_agents=("news",)), {"GOOGLE_API_KEY": True})
    assert boxes(lane)["openai"] == (False, "no key", None) and boxes(lane)["gemini"][0]
    assert lane["note"] == "Agents allowed to call it: News Synthesizer"
    offline = cv.llm_lane(settings(run_mode="offline"), ALL_KEYS)
    assert boxes(offline)["openai"][1] == boxes(offline)["gemini"][1] == "offline mode"
    assert not any(b["primary"] for b in offline["boxes"])         # a last resort is never "primary"


def test_saved_mode_puts_the_saved_answer_first_but_keeps_openai_primary():
    lane = cv.llm_lane(settings(run_mode="saved"), ALL_KEYS)
    assert lane["boxes"][0]["key"] == "saved" and boxes(lane)["openai"][0] and not boxes(lane)["saved"][0]


def test_router_lane_follows_the_mode_and_the_keys():
    assert boxes(cv.router_lane(live(router_mode="llm"), ALL_KEYS))["classifier"][0]
    keyword = boxes(cv.router_lane(live(router_mode="keyword"), ALL_KEYS))
    assert keyword["classifier"][1] == "router.mode: keyword" and keyword["keyword"][0]
    assert boxes(cv.router_lane(live(router_mode="llm"), NO_KEYS))["classifier"][1] == "no LLM"


def test_safety_lane_joins_its_checks_with_plus_and_names_why_one_is_off():
    lane = cv.safety_lane(live(moderation_enabled=True, evaluation_enabled=True), ALL_KEYS)
    assert lane["joiner"] == "+" and not any(b["primary"] for b in lane["boxes"])
    assert all(not b["skipped"] for b in lane["boxes"])
    assert boxes(cv.safety_lane(live(moderation_enabled=False), ALL_KEYS))["moderation"][1] == "turned off"
    assert boxes(cv.safety_lane(settings(run_mode="offline"), ALL_KEYS))["moderation"][1] == "offline mode"
    no_key = boxes(cv.safety_lane(live(), NO_KEYS))
    assert no_key["moderation"][1] == "no OpenAI key" and no_key["answer_check"][1] == "off or no LLM"


def test_data_lanes_in_live_mode_list_every_source_in_order_and_skip_a_keyless_step():
    lanes = {lane["key"]: lane for lane in cv.data_lanes(live(), {**ALL_KEYS, "ALPHA_VANTAGE_API_KEY": False})}
    assert [b["key"] for b in lanes["quotes"]["boxes"]] == [
        "cache", "alpha_vantage", "yfinance", "expired_cache", "offline", "unavailable"]
    assert [b["key"] for b in lanes["history"]["boxes"]][1:3] == ["yfinance", "alpha_vantage"]
    quotes = boxes(lanes["quotes"])
    assert quotes["alpha_vantage"] == (False, "no key", None) and quotes["yfinance"][0]   # yfinance takes over
    assert boxes(lanes["news"])["tavily"][0] and lanes["news"]["source"] == "news"


def test_saved_mode_skips_everything_but_the_offline_files_and_says_why():
    lanes = cv.data_lanes(settings(run_mode="saved", data_mode="mock",
                                   data_sources={"market": "mock", "news": "mock"}), ALL_KEYS)
    for lane in lanes:
        got = boxes(lane)
        assert got["offline"][0] and not got["offline"][1]                    # the offline file is primary
        assert {got[k][1] for k in got if k not in ("offline", "unavailable")} == {"saved mode"}
        assert lane["note"] == "Offline files only (saved mode)."
    mock_live = cv.data_lanes(live(data_sources={"market": "mock", "news": "live"}), ALL_KEYS)
    assert mock_live[0]["note"] == "Offline files only (data mode: mock)." and mock_live[2]["note"] == ""


def turn(minutes_ago, **fields):
    return {"event": "turn", "_time": NOW - timedelta(minutes=minutes_ago), **fields}


def test_log_facts_find_the_llm_router_and_model_last_used():
    records = [
        turn(30, router="llm", input_tokens=50, latency_ms=2000, agents=["finance_qa"]),
        turn(20, router="keyword", input_tokens=0, latency_ms=10, agents=["goals"]),
        {"event": "llm_fallback", "_time": NOW - timedelta(minutes=10, seconds=1)},
        turn(10, router="button", output_tokens=40, latency_ms=3000, agents=["market"]),
        {"event": "embedder_cache_fallback", "_time": NOW - timedelta(minutes=5, seconds=2)},
        {"event": "step_finished", "step": "embedder.load_model", "duration_ms": 4000,
         "_time": NOW - timedelta(minutes=5)},
    ]
    facts = cv.log_facts(records, NOW)
    assert facts["llm"] == ("gemini", NOW - timedelta(minutes=10))           # Gemini took over during that turn
    assert facts["router"] == ("keyword", NOW - timedelta(minutes=20))       # a button press isn't routed
    assert facts["model"] == ("cached_copy", NOW - timedelta(minutes=5))


def test_log_facts_say_openai_when_no_fallback_happened_and_unavailable_when_the_load_failed():
    records = [turn(5, input_tokens=10, latency_ms=500),
               {"event": "llm_fallback", "_time": NOW - timedelta(hours=2)},
               {"event": "step_failed", "step": "embedder.load_model", "duration_ms": 10, "_time": NOW}]
    facts = cv.log_facts(records, NOW)
    assert facts["llm"][0] == "openai" and facts["model"][0] == "unavailable" and facts["router"] is None
    assert cv.log_facts([], NOW) == {"llm": None, "router": None, "model": None, "timings": {}, "agent_avg": {}}


def test_log_facts_average_times_per_lane_and_agent_over_the_window_only():
    records = [
        turn(60 * 30, tools=[{"name": "get_quote", "cache_status": "miss", "latency_ms": 9000}]),   # too old
        turn(30, agents=["market"], latency_ms=1000, input_tokens=5,
             tools=[{"name": "get_quote", "cache_status": "miss", "latency_ms": 800},
                    {"name": "get_quote", "cache_status": "hit", "latency_ms": 2}]),
        turn(20, agents=["market"], latency_ms=3000,
             tools=[{"name": "get_quote", "cache_status": "miss", "latency_ms": 1200},
                    {"name": "kb_search", "cache_status": "n/a", "latency_ms": 150}, "not a dict"]),
        turn(10, agents=["market", "news"], latency_ms=99999),                 # a pair: not one agent's time
        {"event": "step_finished", "step": "finance_qa.llm_answer", "duration_ms": 2500, "_time": NOW},
        {"event": "step_finished", "step": "embedder.load_model", "duration_ms": 9800, "_time": NOW},
        {"event": "step_finished", "step": "retriever.load_index", "duration_ms": 50, "_time": NOW},
    ]
    facts = cv.log_facts(records, NOW)
    assert facts["timings"]["quotes"] == "live call 1.00 s (2) · cache hit 2 ms (1)"
    assert facts["timings"]["kb"] == "search 150 ms (1) · model load 9.80 s (1)"
    assert facts["timings"]["llm"] == "whole turn 1.00 s (1) · LLM answer 2.50 s (1)"
    assert facts["agent_avg"] == {"market": "2.00 s (2)"}


def test_apply_facts_adds_badges_times_and_the_alpha_vantage_count():
    s = live()
    lanes = [cv.llm_lane(s, ALL_KEYS), cv.router_lane(s, ALL_KEYS), *cv.data_lanes(s, ALL_KEYS), cv.kb_lane(s)]
    at = datetime(2026, 12, 21, 9, 30, 5)
    facts = {"llm": ("openai", at), "router": ("classifier", at), "model": ("model", at),
             "timings": {"quotes": "live call 1.00 s (2)"}}
    stats = {market_api.CACHE_NAME: {"last_outcome": {"source": "yfinance", "at": at.timestamp()}},
             news_api.CACHE_NAME: {"last_outcome": {"source": "sample_mock", "at": at.timestamp()}}}
    cv.apply_facts(lanes, facts, stats, av_left=21, av_per_day=25)
    by = {lane["key"]: lane for lane in lanes}
    assert boxes(by["llm"])["openai"][2] == "Last used 09:30:05"
    assert boxes(by["router"])["classifier"][2] and boxes(by["kb"])["model"][2]
    assert boxes(by["quotes"])["yfinance"][2] == boxes(by["history"])["yfinance"][2] == "Last used (market data) 09:30:05"
    assert boxes(by["news"])["offline"][2] == "Last used 09:30:05"           # sample data marks the offline box
    assert by["quotes"]["timing"] == f"Avg, last {cv.TIMING_HOURS} h (calls): live call 1.00 s (2)"
    assert "21 of 25 left today" in next(b for b in by["quotes"]["boxes"] if b["key"] == "alpha_vantage")["lines"]
    assert by["news"]["timing"] == ""


def test_mark_last_reports_a_missing_box():
    lane = cv.router_lane(live(), ALL_KEYS)
    assert not cv.mark_last(lane, "nope", None) and cv.mark_last(lane, "keyword", None)
    assert boxes(lane)["keyword"][2] == "Last used"


def test_last_answered_counts_by_source():
    assert cv.last_answered(None, LABELS) == "Not used yet since the app started."
    assert cv.last_answered({"outcomes": {}}, LABELS).startswith("Not used yet")
    assert (cv.last_answered({"outcomes": {"cache": 1, "alpha_vantage": 3, "odd_source": 1}}, LABELS)
            == "So far: Alpha Vantage 3 · Cache (fresh) 1 · odd_source 1.")   # an unknown source keeps its name


def test_lanes_html_draws_every_box_with_its_badges_and_escapes_text():
    lane = cv.router_lane(live(), ALL_KEYS)
    lane["boxes"][1]["name"] = "<script>x</script>"
    lane["boxes"][1]["last"] = "Last used 09:00:00"
    lane["timing"] = "Avg <1 ms"
    out = cv.lanes_html([lane, cv.safety_lane(live(), NO_KEYS)])
    assert "<style>" in out and out.count('class="cf-lane"') == 2
    assert "★ Primary" in out and "● Last used 09:00:00" in out and "Skipped: no OpenAI key" in out
    assert "<script>" not in out and "&lt;script&gt;" in out and "Avg &lt;1 ms" in out
    assert 'cf-box cf-api cf-skipped' in out and '<span class="cf-join">+</span>' in out
    assert "External API (key, limits)" in out                                # the legend


def test_agent_rows_cover_all_six_with_who_may_call_the_llm_and_the_average_turn():
    rows = cv.agent_rows(live(live_agents=("finance_qa", "news")), ALL_KEYS, {"news": "2.00 s (3)"})
    assert [r["Agent"] for r in rows] == ["Finance Q&A", "Tax Education", "Portfolio Analysis", "Market Analysis",
                                          "Goal Planning", "News Synthesizer"]
    llm = {r["Agent"]: r["LLM"] for r in rows}
    assert llm["Finance Q&A"] == "✅" and llm["Market Analysis"].startswith("⛔ off")
    avg = f"Avg turn, last {cv.TIMING_HOURS} h"
    assert rows[-1][avg] == "2.00 s (3)" and rows[0][avg] == "—"
    assert {r["LLM"] for r in cv.agent_rows(live(), NO_KEYS)} == {"⛔ none available"}


def test_index_status_reports_built_missing_and_a_model_mismatch():
    s = settings(embedding_model="sentence-transformers/all-MiniLM-L6-v2")
    ok = cv.index_status(s, {"embedding_model": s.embedding_model, "built_at": "2026-12-20T04:55:53+00:00",
                             "articles": 105, "glossary_terms": 165})
    assert ok["built"] and "105 articles · 165 glossary terms" in ok["text"] and "same model ✅" in ok["text"]
    assert ok["warning"] == ""
    other = cv.index_status(s, {"embedding_model": "other/model", "built_at": "not a date"})
    assert "other/model" in other["warning"] and "rebuild" in other["warning"] and "unknown time" in other["text"]
    missing = cv.index_status(s, None, "IndexNotBuilt")
    assert not missing["built"] and "IndexNotBuilt" in missing["text"] and "can't search" in missing["warning"]


def test_every_box_kind_has_its_own_fill_and_border():
    """Cache, offline file and last resort were outlined only and looked alike: each kind now has a fill."""
    import re

    rules = dict(re.findall(r"\.cf-(api|lib|cache|sample|end)\{([^}]*)\}", cv.LANE_CSS))
    assert set(rules) == set(cv.KIND_LABELS)
    assert all("background:" in rule for rule in rules.values())
    borders = {re.search(r"border-color:([^;]+)", rule).group(1) for rule in rules.values()}
    assert len(borders) == len(rules)                                   # five different colours
