"""The hidden Admin view: unlocking it, the live cache dashboard, and the docs pages.

Helper functions are tested on hand-made cache snapshots; the view itself through Streamlit's AppTest.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.core.config import get_settings
from src.data import market_api
from src.data.cache import TTLCache
from src.web_app import admin

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(REPO_ROOT / "src" / "web_app" / "app.py")
PASSPHRASE = "correct horse battery staple"


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _snapshot(name="Quotes", ttl=1800):
    """A real cache's stats: a miss, a write, two hits, one expired lookup, outcomes."""
    mono, wall = Clock(0.0), Clock(1_700_000_000.0)     # 22:13:20 UTC; minute boundary at ...:13:00
    cache = TTLCache(ttl, clock=mono, name=name, wall_clock=wall)
    cache.get("quote:AAPL")
    cache.set("quote:AAPL", {"p": 1})
    cache.get("quote:AAPL")
    wall.t += 60                                        # next minute
    cache.get("quote:AAPL")
    cache.set("quote:MSFT", {"p": 2})
    mono.t = ttl + 5
    cache.get("quote:MSFT")                             # expired
    cache.record_outcome("alpha_vantage")
    cache.record_outcome("cache")
    cache.record_outcome("cache")
    return cache.stats()


# --------------------------------------------------------------------------- unlocking


@pytest.mark.parametrize("given, expected, ok", [
    (PASSPHRASE, PASSPHRASE, True), ("wrong", PASSPHRASE, False), ("", PASSPHRASE, False),
    ("", "", False), ("anything", "", False), (PASSPHRASE.upper(), PASSPHRASE, False),
    ("ünïcode", "ünïcode", True),
])
def test_passphrase_matches(given, expected, ok):
    assert admin.passphrase_matches(given, expected) is ok


# --------------------------------------------------------------------------- the figures


def test_summarize_adds_up_the_caches():
    a, b = _snapshot("Quotes"), _snapshot("News")
    total = admin.summarize([a, b])
    assert (total["hits"], total["misses"], total["expired"], total["lookups"]) == (4, 2, 2, 8)
    assert total["hit_rate"] == 0.5 and total["entries"] == 4 and total["fresh_entries"] == 0   # both expired by then
    assert total["since"] == 1_700_000_000.0
    empty = admin.summarize([])
    assert empty["hit_rate"] is None and empty["lookups"] == 0 and empty["since"] is None


def test_timeline_has_every_minute_in_the_window_with_lookups_bucketed():
    stats = [_snapshot()]
    now = 1_700_000_000.0 + 125                           # two minutes after the first event
    tl = admin.timeline_frame(stats, now, minutes=5)
    assert len(tl) == 5 * 1 * 3                          # minutes × caches × lookup kinds
    assert set(tl["event"]) == {"hits", "misses", "expired"}  # writes and sources aren't lookups
    by_minute = tl.groupby(["minute", "event"])["count"].sum()
    first = datetime.fromtimestamp(1_700_000_000 // 60 * 60)
    second = datetime.fromtimestamp(1_700_000_000 // 60 * 60 + 60)
    assert (by_minute[(first, "misses")], by_minute[(first, "hits")]) == (1, 1)
    assert (by_minute[(second, "hits")], by_minute[(second, "expired")]) == (1, 1)
    assert tl["count"].sum() == 4
    assert admin.timeline_frame(stats, now + 3600, minutes=5)["count"].sum() == 0   # older events drop out


def test_outcomes_per_cache_and_entries_tables():
    stats = [_snapshot()]
    out = admin.outcomes_frame(stats)
    assert out.to_dict("records") == [{"cache": "Quotes", "source": "Cache (fresh)", "count": 2},
                                      {"cache": "Quotes", "source": "Alpha Vantage", "count": 1}]
    assert admin.outcomes_frame([]).empty
    per = admin.per_cache_frame(stats).iloc[0]
    assert (per["Cache"], per["Hit rate"], per["Lookups"], per["Writes"], per["Fresh for (min)"]) == ("Quotes", 50.0, 4, 2, 30.0)
    entries = admin.entries_frame(stats).set_index("Key")
    assert entries.loc["quote:AAPL", "State"] == "expired" and entries.loc["quote:AAPL", "Hits"] == 2
    assert pd_isnull(entries.loc["quote:AAPL", "Expires in (min)"])     # expired: no time left shown
    assert list(admin.entries_frame([]).columns)[:3] == ["Cache", "Key", "State"]


def pd_isnull(value) -> bool:
    import pandas as pd
    return bool(pd.isna(value))


def test_unknown_sources_keep_their_name():
    s = _snapshot()
    s["outcomes"] = {"new_provider": 3}
    assert admin.outcomes_frame([s])["source"].tolist() == ["new_provider"]


# --------------------------------------------------------------------------- the docs pages


def test_docs_pages_in_nav_order_then_others(tmp_path):
    for name in ("zeta.html", "config-report.html", "index.html", "agent-flow.html", "notes.txt"):
        (tmp_path / name).write_text("<title>ClariFi — Thing</title>", encoding="utf-8")
    assert [p.name for p in admin.docs_pages(tmp_path)] == ["index.html", "agent-flow.html", "config-report.html",
                                                            "zeta.html"]
    assert admin.page_title(tmp_path / "zeta.html") == "Thing"
    (tmp_path / "bare.html").write_text("<p>no title</p>", encoding="utf-8")
    assert admin.page_title(tmp_path / "bare.html") == "bare"


def test_every_real_docs_page_is_offered():
    names = [p.name for p in admin.docs_pages()]
    assert names[0] == "index.html" and "agent-flow.html" in names and "prompts-and-disclaimers.html" in names


@pytest.mark.parametrize("base, href, target", [
    ("docs/index.html", "architecture-high-level.html", "docs/architecture-high-level.html"),
    ("docs/index.html", "agent-flow.html#roles", "docs/agent-flow.html"),
    ("docs/index.html", "../README.md", "README.md"),
    ("docs/index.html", "../src/data/sample_portfolios/README.md", "src/data/sample_portfolios/README.md"),
    ("README.md", "./docs/index.html", "docs/index.html"),
    ("README.md", "docs/configuration.md#run-modes", "docs/configuration.md"),
    ("docs/a.html", "my%20file.md", "docs/my file.md"),
    ("docs/a.html", "#S2", None), ("docs/a.html", "https://example.com/x.md", None),
    ("docs/a.html", "mailto:x@example.com", None), ("docs/a.html", "data:image/svg+xml,abc", None),
    ("docs/a.html", "../../outside.md", None), ("docs/a.html", "/etc/passwd", None), ("docs/a.html", "", None),
])
def test_links_resolve_to_repo_paths(base, href, target):
    assert admin.resolve_link(base, href) == target


@pytest.mark.parametrize("rel, ok", [
    ("README.md", True), ("src/web_app/app.py", True), ("config.yaml", True), (".env.example", True),
    (".gitignore", True), ("docs/index.html", True), (".env", False), ("docs/.env", False),
    (".env.backup-20261215", False), ("logo.png", False), ("data.bin", False),
])
def test_what_the_viewer_may_show(rel, ok):
    assert admin.viewable(rel) is ok


def _repo(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "index.html").write_text(
        '<a href="other.html">o</a> <a href="../README.md">r</a> <a href="../.env">secret</a> '
        '<a href="../missing.md">m</a> <a href="https://example.com">x</a>', encoding="utf-8")
    (tmp_path / "docs" / "other.html").write_text('<a href="index.html#top">back</a>', encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "<!-- Title -->\n# Read Me\n\nSee [config](config.yaml), [code](src/app.py) and [guide](guide.md).\n\n"
        "## Read Me\n\n| a | b |\n| - | - |\n| 1 | <b>2</b> |\n", encoding="utf-8")
    (tmp_path / "guide.md").write_text("# Guide\n\nOne level deeper.\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("x: <1>\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text('# see [x](notfollowed.md)\nprint("<hi>")\n', encoding="utf-8")
    (tmp_path / "notfollowed.md").write_text("# no\n", encoding="utf-8")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-never", encoding="utf-8")
    return tmp_path


def test_bundle_has_docs_pages_and_the_files_they_reach_but_never_env(tmp_path):
    bundle = admin.build_docs_bundle(_repo(tmp_path))
    assert sorted(bundle) == ["README.md", "config.yaml", "docs/index.html", "docs/other.html", "guide.md",
                              "src/app.py"]                     # followed from Markdown, not from code
    assert not any("sk-never" in page for page in bundle.values())
    assert bundle["docs/index.html"].startswith('<a href="other.html">')   # HTML pages unchanged


def test_markdown_is_rendered_with_github_anchors_and_text_files_escaped(tmp_path):
    bundle = admin.build_docs_bundle(_repo(tmp_path))
    readme = bundle["README.md"]
    assert '<h1 id="read-me">Read Me</h1>' in readme and '<h2 id="read-me-1">Read Me</h2>' in readme
    assert "<table>" in readme and "&lt;b&gt;2&lt;/b&gt;" in readme   # tables; raw HTML shown as text
    assert "Title" not in readme                                       # HTML comments dropped
    assert '<a href="config.yaml">config</a>' in readme
    assert '<p class="path">README.md</p>' in readme
    assert "x: &lt;1&gt;" in bundle["config.yaml"] and 'print(&quot;&lt;hi&gt;&quot;)' in bundle["src/app.py"]


def test_viewer_carries_the_bundle_compressed_with_its_router():
    import base64
    import gzip
    import re as _re
    bundle = {"docs/index.html": "<p>home</p>", "README.md": "<p>readme</p>"}
    page = admin.viewer_html(bundle, "README.md")
    packed = _re.search(r'PACKED = "([A-Za-z0-9+/=]+)"', page).group(1)
    assert json.loads(gzip.decompress(base64.b64decode(packed))) == bundle
    assert 'START = "README.md"' in page and 'HOME = "docs/index.html"' in page
    assert "DecompressionStream('gzip')" in page and "__" not in page.replace("__proto", "")


def test_the_real_bundle_reaches_the_documents_index_links_to():
    bundle = admin.build_docs_bundle()
    for rel in ("docs/index.html", "docs/agent-flow.html", "README.md", "docs/configuration.md"):
        assert rel in bundle, rel
    assert not any(admin.never_shown(rel) for rel in bundle)
    index = bundle["docs/index.html"]
    unreachable = [h for h in admin._HREF_RE.findall(index)
                   if (r := admin.resolve_link("docs/index.html", h)) and r not in bundle]
    assert unreachable == []


# --------------------------------------------------------------------------- the view, through AppTest


def _app(monkeypatch, passphrase: str | None) -> AppTest:
    if passphrase is not None:
        monkeypatch.setenv("ADMIN_PASSPHRASE", passphrase)
    get_settings.cache_clear()
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    return at


def _tab_labels(at) -> list[str]:
    return [t.label for t in at.tabs]


def _unlock(at, passphrase: str) -> AppTest:
    at.sidebar.text_input(key="admin_passphrase_input").input(passphrase)
    next(b for b in at.sidebar.button if b.label == "Unlock").click()
    return at.run()


def test_without_a_passphrase_the_admin_view_is_off(monkeypatch):
    at = _app(monkeypatch, None)
    assert not at.exception
    assert not any("Admin" in label for label in _tab_labels(at))
    assert any("Off" in c.value for c in at.sidebar.caption)
    assert not [t for t in at.sidebar.text_input if t.key == "admin_passphrase_input"]


def test_wrong_passphrase_shows_an_error_and_no_tab(monkeypatch, capsys):
    at = _unlock(_app(monkeypatch, PASSPHRASE), "guess")
    assert not at.exception
    assert any("isn't right" in e.value for e in at.sidebar.error)
    assert not any("Admin" in label for label in _tab_labels(at))
    logs = capsys.readouterr().err
    assert '"wrong_passphrase"' in logs and "guess" not in logs and PASSPHRASE not in logs


def test_right_passphrase_opens_the_admin_tab_with_the_live_dashboard(monkeypatch, capsys):
    market_api.get_quote("AAPL")                        # mock mode: a sample quote, counted as such
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    assert not at.exception
    assert any("Admin" in label for label in _tab_labels(at))
    labels = [m.label for m in at.metric]
    for label in ("Hit rate", "Lookups", "Hits", "Misses", "Stale served", "Entries"):
        assert label in labels
    assert any("Mock mode" in i.value for i in at.info)            # conftest runs in mock mode
    assert at.multiselect(key="admin_cache_pick").value == ["Market quotes", "News searches"]
    assert at.toggle(key="admin_cache_live").value is True
    assert at.segmented_control(key="admin_part").value.endswith("Cache")
    assert not any("clarifi-pill" in m.value or "steps done" in m.value for m in at.markdown)   # no build-progress badge
    logs = capsys.readouterr().err
    assert '"admin_unlock"' in logs and PASSPHRASE not in logs


def test_docs_part_shows_the_viewer_and_stops_the_dashboard(monkeypatch):
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    at.segmented_control(key="admin_part").set_value(":material/description: Docs").run()
    assert not at.exception
    assert at.selectbox(key="admin_docs_page").value == "index.html"
    assert not [m for m in at.metric if m.label == "Hit rate"]      # the cache dashboard isn't running
    at.selectbox(key="admin_docs_page").set_value("agent-flow.html").run()
    assert not at.exception


def test_services_part_shows_lanes_and_no_key_value(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-shown")
    market_api.get_quote("AAPL")                        # mock mode: answered by the sample file
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    at.segmented_control(key="admin_part").set_value(":material/lan: Services").run()
    assert not at.exception
    assert not [m for m in at.metric if m.label == "Hit rate"]      # the cache dashboard isn't running
    [lanes] = at.get("html")
    body = lanes.proto.body
    for title in ("Language model", "Router (which agent answers)", "Safety checks", "Quotes",
                  "History and key figures", "News", "Knowledge-base search model"):
        assert f'<span class="cf-title">{title}' in body
    assert body.count("★ Primary") >= 6 and "Offline files only (data mode: mock)." in body   # conftest: mock mode
    assert "● Last used (market data)" in body                       # the sample quote looked up above
    headings = " ".join(m.value for m in at.markdown)
    assert "Agents" in headings and "Knowledge base" in headings
    assert any(c.startswith("Avg turn, last") for d in at.dataframe for c in d.value.columns)
    labels = [e.label for e in at.expander]
    assert "API keys (2 of 7 set)" in labels                        # OPENAI_API_KEY and ADMIN_PASSPHRASE
    assert not any(label.startswith("MCP server") for label in labels)   # MCP has its own part now
    shown = body + headings + " ".join(c.value for c in at.caption) + " ".join(str(d.value) for d in at.dataframe)
    assert "sk-test-not-shown" not in shown and PASSPHRASE not in shown


def test_services_part_warns_when_the_index_is_missing_and_shows_alpha_vantage_calls_left(monkeypatch):
    from src.rag import retriever

    class NoIndex:
        @property
        def manifest(self):
            raise retriever.IndexNotBuilt("no index found")

    monkeypatch.setattr(retriever, "get_retriever", lambda: NoIndex())
    monkeypatch.setattr(market_api, "alpha_vantage_calls_left", lambda: 21)
    market_api.get_quote("AAPL")
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    at.segmented_control(key="admin_part").set_value(":material/lan: Services").run()
    assert not at.exception
    assert any("index isn't built" in w.value for w in at.warning)
    assert any("Not built (IndexNotBuilt)" in m.value for m in at.markdown)
    assert "21 of 25 left today" in at.get("html")[0].proto.body


def _with_config_report(monkeypatch, tmp_path, present: bool):
    """Make docs/config-report.html (gitignored, written at startup) present or absent for the Docs list."""
    real = [p for p in admin.docs_pages() if p.name != admin.CONFIG_REPORT_PAGE]
    report = tmp_path / admin.CONFIG_REPORT_PAGE
    report.write_text("<title>ClariFi — Configuration Report</title>", encoding="utf-8")
    monkeypatch.setattr(admin, "docs_pages", lambda *a, **k: real + ([report] if present else []))


def test_services_button_opens_the_config_report_in_docs(monkeypatch, tmp_path):
    _with_config_report(monkeypatch, tmp_path, present=True)
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    at.segmented_control(key="admin_part").set_value(":material/lan: Services").run()
    button = at.button(key="admin_open_config_report")
    assert not button.disabled
    button.click().run()
    assert not at.exception
    assert at.segmented_control(key="admin_part").value.endswith("Docs")
    assert at.selectbox(key="admin_docs_page").value == admin.CONFIG_REPORT_PAGE


def test_services_button_is_off_until_the_config_report_is_written(monkeypatch, tmp_path):
    _with_config_report(monkeypatch, tmp_path, present=False)
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    at.segmented_control(key="admin_part").set_value(":material/lan: Services").run()
    assert not at.exception
    assert at.button(key="admin_open_config_report").disabled


def test_admin_parts_are_cache_metrics_docs_services_mcp(monkeypatch):
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    assert [o.split(": ", 1)[1] for o in at.segmented_control(key="admin_part").options] == [
        "Cache", "Metrics", "Docs", "Services", "MCP"]


def test_mcp_part_shows_tools_setup_and_use_from_the_log(monkeypatch, tmp_path):
    from src.web_app import mcp_view

    now = datetime.now().astimezone()
    log = _write_log(tmp_path / "clarifi.jsonl", [
        {"ts": now.isoformat(), "level": "INFO", "event": "mcp_tool_called", "tool": "get_quote", "ok": True,
         "error": None, "latency_ms": 300},
        {"ts": now.isoformat(), "level": "INFO", "event": "mcp_tool_called", "tool": "get_article", "ok": False,
         "error": "ToolProblem", "latency_ms": 20}])
    monkeypatch.setattr(metrics, "log_file_paths", lambda: [log])
    mcp_view._log_records.clear()
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    at.segmented_control(key="admin_part").set_value(":material/cable: MCP").run()
    assert not at.exception
    tools = next(d.value for d in at.dataframe if "What it does" in d.value.columns)
    assert list(tools["Tool"]) == ["search_knowledge_base", "get_article", "get_glossary_term", "list_categories",
                                   "get_quote", "analyze_portfolio"]
    assert '"mcpServers"' in at.code[0].value and "src.mcp_server.server" in at.code[0].value
    usage = next(d.value for d in at.dataframe if "Last call" in d.value.columns).set_index("Tool")
    assert usage.loc["get_quote", "Calls"] == 1 and usage.loc["search_knowledge_base", "Calls"] == 0
    assert any("2 calls" in c.value for c in at.caption)
    assert "Recent errors (1)" in [e.label for e in at.expander]


def test_mcp_part_with_no_calls_and_with_the_log_file_off(monkeypatch, tmp_path):
    from src.web_app import mcp_view

    monkeypatch.setattr(metrics, "log_file_paths", lambda: [_write_log(tmp_path / "clarifi.jsonl", [])])
    mcp_view._log_records.clear()
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    at.segmented_control(key="admin_part").set_value(":material/cable: MCP").run()
    assert not at.exception
    assert any("No tool calls in this window" in c.value for c in at.caption)
    assert any("None in this window." in c.value for c in at.caption)
    monkeypatch.setattr(metrics, "log_file_target", lambda: None)
    at.run()
    assert not at.exception and any("log file is off" in i.value for i in at.info)


def test_lock_removes_the_admin_tab(monkeypatch):
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    next(b for b in at.sidebar.button if b.label == "Lock").click()
    at.run()
    assert not any("Admin" in label for label in _tab_labels(at))


def test_dashboard_counts_follow_lookups_between_refreshes(monkeypatch):
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    cache = market_api.get_market_client().cache
    cache.set("quote:T", {"p": 1})
    cache.get("quote:T")
    cache.get("quote:T")
    at.run()
    assert next(m for m in at.metric if m.label == "Hits").value == "2"
    assert next(m for m in at.metric if m.label == "Hit rate").value == "100%"


def test_admin_unlock_state_is_ignored_when_the_passphrase_is_removed(monkeypatch):
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    monkeypatch.setenv("ADMIN_PASSPHRASE", "")
    get_settings.cache_clear()
    at.run()
    assert not any("Admin" in label for label in _tab_labels(at))
    assert json.dumps(at.session_state["admin_unlocked"]) == "true"   # stale flag alone opens nothing


# --------------------------------------------------------------------------- Metrics, from the log file

from dataclasses import replace  # noqa: E402
from datetime import timedelta, timezone  # noqa: E402

from src.core import config as config_module  # noqa: E402
from src.core import logger as logger_module  # noqa: E402
from src.core.logger import log_event, log_turn  # noqa: E402
from src.web_app import metrics  # noqa: E402

T0 = datetime(2026, 12, 17, 18, 0, 0, tzinfo=timezone.utc)


def _turn(minutes: float, latency_ms: int, agents=("market",), *, errors=(), tools=None, router="keyword",
          tokens=(0, 0)) -> dict:
    return {"ts": (T0 + timedelta(minutes=minutes)).isoformat(timespec="milliseconds"), "level": "INFO",
            "event": "turn", "request_id": f"r{minutes}", "thread_id": "t", "agents": list(agents),
            "router": router, "latency_ms": latency_ms, "errors": list(errors),
            "tools": tools if tools is not None else [], "input_tokens": tokens[0], "output_tokens": tokens[1]}


def _event(minutes: float, event: str, level: str = "WARNING") -> dict:
    return {"ts": (T0 + timedelta(minutes=minutes)).isoformat(timespec="milliseconds"), "level": level,
            "event": event}


def _write_log(path: Path, lines: list) -> Path:
    path.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return path


def _records(tmp_path, lines):
    records, unreadable = metrics.read_records([_write_log(tmp_path / "clarifi.jsonl", lines)])
    return records, unreadable


def test_read_records_keeps_turns_and_problems_and_counts_bad_lines(tmp_path):
    lines = [_turn(0, 100), _event(1, "market_fallback"), {"ts": T0.isoformat(), "level": "INFO",
             "event": "portfolio_loaded"}, '{"ts": "2026-12-17T18:', "[1, 2]", {"level": "ERROR", "event": "x"},
             {"ts": "not a time", "event": "turn"}, ""]
    records, unreadable = _records(tmp_path, lines)
    assert [r["event"] for r in records] == ["turn", "market_fallback"]     # ordinary INFO events skipped
    assert unreadable == 4                    # cut-off line, a list, no ts, bad ts; blank lines ignored
    assert records[0]["_time"] == T0.astimezone().replace(tzinfo=None)   # UTC → local, like the dashboard


def test_read_records_keeps_named_info_events_only_when_asked(tmp_path):
    """The Services part's step timings are INFO records; Metrics still skips them."""
    lines = [{"ts": "2026-12-21T10:00:00+00:00", "level": "INFO", "event": "step_finished", "step": "x", "duration_ms": 5},
             {"ts": "2026-12-21T10:00:01+00:00", "level": "INFO", "event": "saved_answer"}]
    path = _write_log(tmp_path / "clarifi.jsonl", lines)
    assert metrics.read_records([path])[0] == []
    records, _ = metrics.read_records([path], frozenset({"step_finished"}))
    assert [r["event"] for r in records] == ["step_finished"]


def test_read_records_reads_rotated_files_oldest_first_and_skips_missing(tmp_path):
    old = _write_log(tmp_path / "clarifi.jsonl.1", [_turn(0, 100)])
    new = _write_log(tmp_path / "clarifi.jsonl", [_turn(5, 200)])
    records, _ = metrics.read_records([old, tmp_path / "gone.jsonl", new])
    assert [r["latency_ms"] for r in records] == [100, 200]


def test_turns_summary_median_p95_errors_and_tokens(tmp_path):
    lines = [_turn(i, ms) for i, ms in enumerate([100, 200, 300, 400, 1000])]
    lines.append(_turn(6, 500, errors=["quote_unavailable"], tokens=(900, 200)))
    records, _ = _records(tmp_path, lines)
    turns = metrics.turns_frame(records)
    assert list(turns.columns) == metrics.TURN_COLUMNS and len(turns) == 6
    summary = metrics.summarize_turns(turns)
    assert summary["turns"] == 6 and summary["median_ms"] == 350.0
    assert summary["p95_ms"] == pytest.approx(875.0)       # linear interpolation between 500 and 1000
    assert (summary["error_turns"], summary["error_rate"]) == (1, pytest.approx(1 / 6))
    assert (summary["input_tokens"], summary["output_tokens"]) == (900, 200)
    assert turns.iloc[-1]["errors"] == "quote_unavailable"


def test_summary_of_no_turns_has_no_latency():
    summary = metrics.summarize_turns(metrics.turns_frame([]))
    assert summary["turns"] == 0 and summary["median_ms"] is None and summary["error_rate"] is None


def test_agent_labels_for_pairs_out_of_scope_and_rejected_turns():
    assert metrics.agents_label(["market", "news"], "keyword") == "Market Analysis + News Synthesizer"
    assert metrics.agents_label([], "keyword") == "No agent (out of scope)"
    assert metrics.agents_label([], "guard") == "Rejected by input check"
    assert metrics.agents_label(["someday"], "llm") == "someday"


def test_latency_by_agent_busiest_first(tmp_path):
    lines = [_turn(0, 100, ["goals"]), _turn(1, 300, ["market"]), _turn(2, 500, ["market"]),
             _turn(3, 900, ["market"]), _turn(4, 50, [])]
    records, _ = _records(tmp_path, lines)
    by_agent = metrics.latency_by_agent(metrics.turns_frame(records))
    assert list(by_agent["agents"]) == ["Market Analysis", "Goal Planning", "No agent (out of scope)"]
    market = by_agent.iloc[0]
    assert (market["turns"], market["median_ms"], market["p95_ms"]) == (3, 500.0, pytest.approx(860.0))
    assert metrics.latency_by_agent(metrics.turns_frame([])).empty


def test_the_router_column_says_who_routed_in_words(tmp_path):
    lines = [_turn(0, 100, router="llm"), _turn(1, 100, router="keyword"), _turn(2, 100, router="reply"),
             _turn(3, 100, router="button"), _turn(4, 100, [], router="guard"), _turn(5, 100, router="someday")]
    records, _ = _records(tmp_path, lines)
    assert list(metrics.turns_frame(records)["router"]) == ["LLM", "Keyword rules", "Your reply", "A button",
                                                             "Input check", "someday"]


def test_turns_frame_tolerates_odd_fields(tmp_path):
    odd = {**_turn(0, 100), "latency_ms": "slow", "tools": "none", "errors": None, "input_tokens": True}
    records, _ = _records(tmp_path, [odd])
    row = metrics.turns_frame(records).iloc[0]
    assert (row["latency_ms"], row["tools"], row["errors"], row["input_tokens"]) == (0, 0, "", 0)


def test_tools_frame_counts_calls_success_latency_and_cache_status(tmp_path):
    quote = {"name": "get_quote", "ok": True, "latency_ms": 10}
    lines = [_turn(0, 100, tools=[{**quote, "cache_status": "miss", "latency_ms": 400},
                                  {**quote, "cache_status": "hit", "latency_ms": 2}]),
             _turn(1, 100, tools=[{**quote, "cache_status": "fallback", "ok": False, "latency_ms": 20},
                                  {"name": "goal_calculator", "ok": True, "cache_status": "n/a", "latency_ms": 1},
                                  "not a tool"])]
    records, _ = _records(tmp_path, lines)
    tools = metrics.tools_frame(records)
    assert list(tools["Tool"]) == ["get_quote", "goal_calculator"]
    q = tools.iloc[0]
    assert (q["Calls"], q["Succeeded (%)"], q["Median (ms)"]) == (3, 66.7, 20.0)
    assert (q["Cache hits"], q["Cache misses"], q["Fallbacks"]) == (1, 1, 1)
    assert tools.iloc[1]["Cache hits"] == 0                  # "n/a" isn't a cache status
    assert metrics.tools_frame([]).empty


def test_problems_frame_groups_by_event_with_last_seen(tmp_path):
    lines = [_event(0, "market_fallback"), _event(9, "market_fallback"), _event(3, "agent_error", "ERROR"),
             _turn(4, 100)]
    records, _ = _records(tmp_path, lines)
    problems = metrics.problems_frame(records)
    assert list(problems["Event"]) == ["market_fallback", "agent_error"]
    assert list(problems["Count"]) == [2, 1] and list(problems["Level"]) == ["WARNING", "ERROR"]
    assert problems.iloc[0]["Last seen"] == (T0 + timedelta(minutes=9)).astimezone().replace(tzinfo=None)


def test_window_filter_and_ms_formatting(tmp_path):
    records, _ = _records(tmp_path, [_turn(0, 100), _turn(90, 100), _turn(170, 100)])
    now = (T0 + timedelta(minutes=180)).astimezone().replace(tzinfo=None)
    assert len(metrics.in_window(records, 1, now)) == 1
    assert len(metrics.in_window(records, 24, now)) == 3
    assert metrics.in_window(records, None, now) == records
    assert (metrics.format_ms(None), metrics.format_ms(340), metrics.format_ms(1840)) == ("—", "340 ms", "1.84 s")


def _open_metrics(monkeypatch) -> AppTest:
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    at.segmented_control(key="admin_part").set_value(":material/monitoring: Metrics").run()
    return at


def test_metrics_part_reads_turns_written_by_the_app(monkeypatch):
    log_turn(request_id="r1", thread_id="t", agents=["market"], confidence=1.0, router="keyword",
             tools=[{"name": "get_quote", "ok": True, "cache_status": "hit", "latency_ms": 3}],
             latency_ms=1200, input_tokens=0, output_tokens=0, errors=[])
    log_turn(request_id="r2", thread_id="t", agents=["goals"], confidence=1.0, router="keyword",
             tools=[], latency_ms=8000, input_tokens=0, output_tokens=0, errors=["llm_unavailable"])
    log_event("market_fallback", level="WARNING", symbol="AAPL", source="sample_data")
    at = _open_metrics(monkeypatch)
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Turns"] == "2" and values["Errors"] == "1"
    assert values["Median latency"] == "4.60 s" and values["95th percentile"] == "7.66 s"
    assert int(values["Warnings"]) >= 1
    assert "Hit rate" not in values                                   # the cache dashboard isn't running
    assert at.segmented_control(key="admin_metrics_window").value == "Last 24 hours"
    keys = {c.key for c in at.get("plotly_chart")}
    assert {"admin_metrics_latency", "admin_metrics_by_agent"} <= keys
    at.segmented_control(key="admin_metrics_window").set_value("Last hour").run()
    assert not at.exception and next(m for m in at.metric if m.label == "Turns").value == "2"
    at.button(key="admin_metrics_refresh").click().run()
    assert not at.exception


def test_metrics_part_with_no_log_file_yet(monkeypatch, tmp_path):
    monkeypatch.setattr(logger_module, "FILE_OVERRIDE", tmp_path / "empty" / "clarifi.jsonl")
    at = _open_metrics(monkeypatch)
    # Starting the app logs a line or two (the config report), so the file may exist with no turns.
    assert not at.exception
    assert any("No log file yet" in i.value or "No chat turns" in i.value for i in at.info)


def test_metrics_part_when_the_log_file_is_off(monkeypatch):
    at = _unlock(_app(monkeypatch, PASSPHRASE), PASSPHRASE)
    settings = replace(get_settings(), log_file_enabled=False)
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    at.segmented_control(key="admin_part").set_value(":material/monitoring: Metrics").run()
    assert not at.exception
    assert any("log file is off" in i.value for i in at.info)


def test_render_metrics_says_no_log_file_yet(monkeypatch, tmp_path):
    monkeypatch.setattr(metrics, "log_file_target", lambda: (tmp_path / "clarifi.jsonl", 1024, 1))
    monkeypatch.setattr(metrics, "log_file_paths", lambda: [])
    at = AppTest.from_function(_render_metrics_script)
    at.run()
    assert not at.exception and any("No log file yet" in i.value for i in at.info)


def _render_metrics_script():
    from src.core.config import get_settings as gs
    from src.web_app import metrics as m

    m.render_metrics(gs())
