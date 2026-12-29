"""Configuration report (src/core/config_report.py) and its settings: unit and integration tests."""
from __future__ import annotations

import json
import textwrap
from dataclasses import fields
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.core import config, config_report
from src.core.config import ConfigError, Settings, load_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(REPO_ROOT / "src" / "web_app" / "app.py")
FAKE_KEY = "sk-test-FAKE0123456789abcdef"
FAKE_TV = "tvly-FAKE-9876543210"


def _write(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def _report(tmp_path: Path, yaml_text: str = "", environ: dict | None = None, env_text: str | None = None):
    """Build a report from scratch layers (never the real config.yaml or .env)."""
    cfg = _write(tmp_path / "config.yaml", yaml_text)
    env_file = _write(tmp_path / "test.env", env_text) if env_text is not None else tmp_path / "none.env"
    environ = environ or {}
    settings = load_settings(environ=environ, config_path=cfg, env_file=env_file)
    return config_report.build_report(settings, environ=environ, env_file=env_file, config_path=cfg)


def _row(report, yaml_path):
    return next(r for r in report.settings_rows if r[0] == yaml_path)


def _key(report, name):
    return next(r for r in report.key_rows if r[0] == name)


# --------------------------------------------------------------------------- settings


def test_config_report_settings_defaults_and_yaml(tmp_path):
    s = load_settings(environ={}, config_path=tmp_path / "none.yaml", env_file=None)
    assert (s.config_report_on_startup, s.config_report_path) == (True, "docs/config-report.html")
    cfg = _write(tmp_path / "c.yaml", "config_report: {on_startup: false, path: out/r.html}\n")
    s = load_settings(environ={}, config_path=cfg, env_file=None)
    assert (s.config_report_on_startup, s.config_report_path) == (False, "out/r.html")


@pytest.mark.parametrize("yaml_text, setting", [
    ("config_report: {on_startup: 'yes'}\n", "config_report.on_startup"),
    ("config_report: {path: '  '}\n", "config_report.path"),
    ("config_report: 3\n", "config_report"),
])
def test_config_report_invalid_settings_name_the_setting(tmp_path, yaml_text, setting):
    cfg = _write(tmp_path / "c.yaml", yaml_text)
    with pytest.raises(ConfigError, match=setting.replace(".", r"\.")):
        load_settings(environ={}, config_path=cfg, env_file=None)


def test_real_config_yaml_enables_report_on_startup():
    s = config.get_settings()
    assert s.config_report_on_startup is True and s.config_report_path == "docs/config-report.html"


# --------------------------------------------------------------------------- sources


def test_sources_follow_the_loader_precedence(tmp_path):
    r = _report(
        tmp_path,
        "llm: {temperature: 0.5}\ndata: {mode: mock}\n",
        environ={"LOG_LEVEL": "debug", "DATA_MODE": ""},
        env_text="MODEL_NAME=from-dotenv\nDATA_MODE=live\n",
    )
    assert _row(r, "llm.model")[2:4] == ("from-dotenv", ".env")
    assert _row(r, "log_level")[2:4] == ("DEBUG", "environment")
    assert _row(r, "llm.temperature")[2:4] == ("0.5", "config.yaml")
    assert _row(r, "rag.top_k")[2:4] == ("6", "default")
    # A blank process variable hides .env, exactly as in load_settings.
    assert _row(r, "data.mode")[2:4] == ("mock", "config.yaml")


def test_cache_duration_variable_is_reported_as_the_ttl_source(tmp_path):
    r = _report(tmp_path, environ={"CACHE_DURATION_MINUTES": "10"})
    assert _row(r, "cache.market_data_ttl_minutes")[2:4] == ("10", "environment")
    assert _row(r, "cache.news_ttl_minutes")[2:4] == ("10", "environment")


def test_every_setting_is_documented_in_the_report_and_configuration_md():
    secret = {"openai_api_key", "alpha_vantage_api_key", "tavily_api_key", "google_api_key", "admin_passphrase",
              "langsmith_api_key"}
    documented = {d.attr for d in config_report.SETTING_DOCS}
    assert documented == {f.name for f in fields(Settings)} - secret
    text = (REPO_ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
    for d in config_report.SETTING_DOCS:
        assert d.yaml_path in text, f"configuration.md doesn't mention {d.yaml_path}"
        assert d.env_var is None or d.env_var in text
    for name, _ in config_report.API_KEYS:
        assert name in text


# --------------------------------------------------------------------------- keys never leak


def test_keys_show_only_set_or_not_and_never_their_values(tmp_path):
    r = _report(tmp_path, environ={"OPENAI_API_KEY": FAKE_KEY, "GOOGLE_API_KEY": ""},
                env_text=f"TAVILY_API_KEY={FAKE_TV}\n")
    assert _key(r, "OPENAI_API_KEY")[1:3] == (True, "environment")
    assert _key(r, "TAVILY_API_KEY")[1:3] == (True, ".env")
    assert _key(r, "GOOGLE_API_KEY")[1:3] == (False, "not set")
    page = config_report.render_html(r)
    assert FAKE_KEY not in page and FAKE_TV not in page
    assert FAKE_KEY not in repr(r) and FAKE_TV not in repr(r)
    assert "OPENAI_API_KEY" in page


# --------------------------------------------------------------------------- behaviour and warnings


def _area(report, title):
    return next(a for a in report.areas if a.title == title)


def test_mock_mode_serves_samples_without_warnings_about_keys(tmp_path):
    r = _report(tmp_path, "data: {mode: mock}\n")
    assert any("sample data" in line for line in _area(r, "Market data").lines)
    assert not any("key isn't set" in w for w in r.warnings)


def test_live_mode_lists_the_source_chain_and_warns_about_missing_keys(tmp_path):
    r = _report(tmp_path, "data: {mode: live}\n", environ={"TAVILY_API_KEY": FAKE_TV})
    market = " ".join(_area(r, "Market data").lines)
    assert "Alpha Vantage (skipped: no key)" in market and "yfinance" in market
    news = " ".join(_area(r, "News").lines)
    assert "Tavily →" in news and "skipped" not in news
    assert any("Market data" in w and "Alpha Vantage" in w for w in r.warnings)
    assert not any(w.startswith("News") for w in r.warnings)


def test_llm_area_reflects_the_openai_key(tmp_path):
    with_key = " ".join(_area(_report(tmp_path, environ={"OPENAI_API_KEY": FAKE_KEY}), "Language model").lines)
    without = " ".join(_area(_report(tmp_path), "Language model").lines)
    assert "gpt-4o-mini" in with_key and FAKE_KEY not in with_key
    assert "No OpenAI key" in without


def test_unknown_planned_and_unused_entries_are_flagged(tmp_path, monkeypatch):
    # Nothing is planned right now, so a made-up entry stands in for the next one.
    monkeypatch.setattr(config_report, "PLANNED_YAML", {"llm.someday": "a later version"})
    r = _report(tmp_path, "router: {mode: keyword, max_agnets: 3}\nllm: {live_agents: [market], someday: 1}\n",
                environ={"SERPAPI_API_KEY": "x-FAKE"})
    joined = " ".join(r.warnings)
    assert "router.max_agnets" in joined and "doesn't recognise" in joined
    assert "router.mode" not in joined and "llm.live_agents" not in joined
    assert "llm.someday" in joined and "isn't read yet" in joined
    assert "SERPAPI_API_KEY is set but nothing uses it" in joined
    assert "Live agents: <b>market</b>" in " ".join(_area(r, "Development switches").lines)


def test_built_status_comes_from_the_code(tmp_path, monkeypatch):
    assert _area(_report(tmp_path), "Market data").status == "active"    # src/data/market_api.py
    assert _area(_report(tmp_path), "News").status == "active"           # src/data/news_api.py
    monkeypatch.setattr(config_report, "_module_exists", lambda name: False)
    assert _area(_report(tmp_path), "News").status == "planned"


def test_market_mode_and_its_source_follow_the_per_source_switch(tmp_path):
    r = _report(tmp_path, "data: {mode: live, sources: {market: mock}}\n", environ={"DATA_MODE": "live"})
    market = " ".join(_area(r, "Market data").lines)
    assert "Mode <b>mock</b>" in market and "data.sources.market" in market
    r = _report(tmp_path, "data: {mode: live, sources: {market: live}}\n", environ={"DATA_MODE": "mock"})
    assert "DATA_MODE=mock" in " ".join(_area(r, "Market data").lines)
    assert _row(r, "data.sources")[2] == "market mock · news mock"
    assert not any("data.sources" in w for w in r.warnings)   # it's read now
    r = _report(tmp_path, "data: {sources: {news: mock}}\n", environ={"DATA_MODE": "live"})
    assert not any("data.sources" in w for w in r.warnings)                              # read, so not flagged
    assert "Mode <b>mock</b>" in " ".join(_area(r, "News").lines)


def test_html_escapes_values(tmp_path):
    r = _report(tmp_path, "llm: {model: '<script>x</script>'}\n")
    page = config_report.render_html(r)
    assert "<script>x</script>" not in page and "&lt;script&gt;" in page


# --------------------------------------------------------------------------- writing


def test_write_report_uses_the_test_override_not_docs():
    path, report = config_report.write_report()
    assert path == config_report.OUTPUT_OVERRIDE and path.is_file()
    assert REPO_ROOT / "docs" not in path.parents
    assert "Configuration Report" in path.read_text(encoding="utf-8")


def test_output_path_is_relative_to_the_repo_root(monkeypatch):
    monkeypatch.setattr(config_report, "OUTPUT_OVERRIDE", None)
    assert config_report.output_path() == config.REPO_ROOT / "docs" / "config-report.html"


def test_cli_writes_prints_summary_and_opens(tmp_path, capsys):
    opened = []
    out = tmp_path / "r.html"
    assert config_report.main(["--out", str(out), "--open"], opener=opened.append) == 0
    printed = capsys.readouterr().out
    assert out.is_file() and f"Wrote {out}" in printed and "settings" in printed
    assert opened == [out.resolve().as_uri()]


# --------------------------------------------------------------------------- app startup (integration)


def test_app_startup_writes_the_report_once():
    st.cache_resource.clear()
    path = config_report.OUTPUT_OVERRIDE
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception and path.is_file()
    path.unlink()
    at.run()   # a rerun of the same process doesn't write it again
    assert not path.exists()


def test_app_startup_respects_the_off_switch(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, "CONFIG_PATH", _write(tmp_path / "c.yaml", "config_report: {on_startup: false}\n"))
    config.get_settings.cache_clear()
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception and not config_report.OUTPUT_OVERRIDE.exists()


def test_app_startup_survives_a_write_failure(monkeypatch, capsys):
    st.cache_resource.clear()

    def fail(**_):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(config_report, "write_report", fail)
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception and [t.label for t in at.tabs] == [":material/person: Profile"]   # no profile yet
    logged = capsys.readouterr().err
    assert "config_report_failed" in logged and "PermissionError" in logged
    assert "read-only file system" not in logged


def test_llm_area_names_real_and_sample_agents_from_the_code(tmp_path, monkeypatch):
    lines = _area(_report(tmp_path), "Language model").lines
    assert "sample answer" not in " ".join(lines)
    agents = next(line for line in lines if line.startswith("Agents:"))
    assert agents == ("Agents: real answers from Finance Q&amp;A, Portfolio Analysis, Market Analysis, Goal Planning, "
                      "News, Tax Education.")

    stub = tmp_path / "stub_agent.py"
    stub.write_text('def handle():\n    return {"data": {"stub": True}}\n', encoding="utf-8")
    real = tmp_path / "real_agent.py"
    real.write_text("def handle():\n    return {}\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert config_report._agent_is_stub("stub_agent") and not config_report._agent_is_stub("real_agent")
    assert config_report._agent_is_stub("no_such_agent_module")             # missing counts as not built

    monkeypatch.setattr(config_report, "AGENT_MODULES", (("A", "real_agent"),))
    assert config_report._agents_line() == "Agents: real answers from A."
    monkeypatch.setattr(config_report, "AGENT_MODULES", (("B", "stub_agent"),))
    assert config_report._agents_line() == "Agents: no agent gives real answers yet; sample answers from B."


# --------------------------------------------------------------------------- observability


def test_the_report_says_whether_langsmith_traces_and_how_turns_are_priced(tmp_path):
    lines = _area(_report(tmp_path), "Observability").lines
    assert lines[0].startswith("LangSmith tracing: off (no LANGSMITH_API_KEY)") and "has no price" in lines[1]
    assert _key(_report(tmp_path), "LANGSMITH_API_KEY")[1:3] == (False, "not set")

    priced = "observability:\n  prices_per_million_tokens:\n    gpt-4o-mini: {input: 0.15, output: 0.6}\n"
    on = _report(tmp_path, priced, environ={"LANGSMITH_API_KEY": FAKE_KEY})
    lines = _area(on, "Observability").lines
    assert "on, to project <b>clarifi</b>, 100% of graph runs" in lines[0] and "metadata only" in lines[0]
    assert "$0.15 in and $0.6 out per million tokens" in lines[1]
    assert _key(on, "LANGSMITH_API_KEY")[1] is True and FAKE_KEY not in json.dumps(on.key_rows)

    saved = _report(tmp_path, environ={"LANGSMITH_API_KEY": FAKE_KEY, "RUN_MODE": "saved"})
    assert "run mode <b>saved</b> isn't in observability.run_modes" in _area(saved, "Observability").lines[0]


def test_model_names_under_prices_arent_flagged_as_misspelt(tmp_path):
    r = _report(tmp_path, "observability:\n  prices_per_million_tokens:\n    my-model: {input: 1, output: 2}\n")
    assert not any("my-model" in w for w in r.warnings)
    assert _row(r, "observability.prices_per_million_tokens")[2] == "my-model (input 1.0 · output 2.0)"
