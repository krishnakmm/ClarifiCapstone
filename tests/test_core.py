"""Core test-harness checks.

Unit tests: every ``src`` package imports; the offline fixture blanks keys, sets mock mode, and
blocks the network (raw sockets, DNS, and a real HTTP client) while allowing localhost.

Integration tests: a separate pytest run, using this repo's own ``pytest.ini`` and
``tests/conftest.py``, proves that a swallowed network attempt still fails the test, that ``live``
tests are deselected by default, and that ``*_eval.py`` files are collected.
"""
from __future__ import annotations

import importlib
import os
import pkgutil
import shutil
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.conftest import API_KEY_VARS, NetworkBlockedError

REPO_ROOT = Path(__file__).resolve().parents[1]

# The 7 reference-skeleton packages plus mcp_server.
EXPECTED_PACKAGES = {"agents", "core", "data", "rag", "web_app", "utils", "workflow", "mcp_server"}

# TEST-NET-3 (RFC 5737): reserved for documentation, never routed. Using a literal IP keeps the
# test from triggering a real DNS lookup even if the guard were broken.
UNROUTABLE_IP = "203.0.113.10"


# --------------------------------------------------------------------------- unit tests


def _src_modules() -> list[str]:
    import src

    return sorted(m.name for m in pkgutil.walk_packages(src.__path__, prefix="src."))


def test_expected_src_packages_exist():
    top_level = {name.split(".")[1] for name in _src_modules()}
    assert EXPECTED_PACKAGES <= top_level, f"missing src packages: {EXPECTED_PACKAGES - top_level}"


@pytest.mark.parametrize("module", ["src", *_src_modules()])
def test_every_src_package_imports(module):
    importlib.import_module(module)


def test_offline_env_blanks_keys_and_sets_mock_mode():
    for var in API_KEY_VARS:
        assert os.environ.get(var) == "", f"{var} should be blank in offline tests"
    assert os.environ["DATA_MODE"] == "mock"


def test_blocks_connection_to_remote_ip(network_guard):
    with pytest.raises(NetworkBlockedError, match="Network access blocked"):
        socket.create_connection((UNROUTABLE_IP, 80), timeout=1)
    assert len(network_guard.attempts) == 1 and UNROUTABLE_IP in network_guard.attempts[0]
    network_guard.clear()  # expected here; don't fail at teardown


def test_blocks_dns_lookup(network_guard):
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("example.com", 443)
    assert network_guard.attempts == ["DNS lookup of 'example.com'"]
    network_guard.clear()


def test_blocks_http_client(network_guard):
    requests = pytest.importorskip("requests")
    with pytest.raises(NetworkBlockedError):
        requests.get("https://example.com", timeout=1)
    assert network_guard.attempts, "the HTTP request should have been blocked"
    network_guard.clear()


def test_allows_localhost(network_guard):
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            conn, _ = server.accept()
            conn.close()
    assert socket.getaddrinfo("localhost", port)
    assert network_guard.attempts == []


# --------------------------------------------------------------------------- integration tests


def _run_pytest_in(tmp_path: Path, files: dict[str, str]) -> subprocess.CompletedProcess:
    """Run pytest in a scratch project that uses this repo's real pytest.ini and conftest.py."""
    shutil.copy(REPO_ROOT / "pytest.ini", tmp_path / "pytest.ini")
    (tmp_path / "tests").mkdir()
    shutil.copy(REPO_ROOT / "tests" / "conftest.py", tmp_path / "tests" / "conftest.py")
    (tmp_path / "tests" / "__init__.py").write_text("")
    for name, body in files.items():
        (tmp_path / "tests" / name).write_text(textwrap.dedent(body))
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rA"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )


def test_swallowed_network_attempt_still_fails_the_test(tmp_path):
    result = _run_pytest_in(tmp_path, {"test_sneaky.py": f"""
        import socket

        def test_hides_the_error():
            try:
                socket.create_connection(("{UNROUTABLE_IP}", 80), timeout=1)
            except Exception:
                pass  # code under test swallowing the failure
    """})
    assert result.returncode == 1, result.stdout + result.stderr
    assert "tried to use the network" in result.stdout


def test_live_tests_are_deselected_and_eval_files_collected(tmp_path):
    result = _run_pytest_in(tmp_path, {
        "test_mixed.py": """
            import pytest

            @pytest.mark.live
            def test_needs_real_keys():
                raise AssertionError("live tests must not run by default")

            def test_offline():
                pass
        """,
        "sample_eval.py": """
            def test_eval_case():
                pass
        """,
    })
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout and "1 deselected" in result.stdout
    assert "sample_eval.py::test_eval_case" in result.stdout


# =========================================================================== shared contracts
# Shared contracts: settings, state, disclaimers, logging, base agent.

import json  # noqa: E402
import logging  # noqa: E402
from types import MappingProxyType  # noqa: E402

from src.core import config as config_module  # noqa: E402
from src.core.base_agent import (  # noqa: E402
    FRIENDLY_ERRORS,
    BaseAgent,
    LLMUnavailable,
    education_rules,
    get_llm,
)
from src.core.config import ConfigError, Settings, get_settings, load_settings  # noqa: E402
from src.core.disclaimers import (  # noqa: E402
    GENERAL_DISCLAIMER,
    MARKET_DISCLAIMER,
    NOTE_RULES,
    NOTES,
    TAX_DISCLAIMER,
    combine,
    disclaimer_notes,
)
from src.core.logger import REDACTED, get_logger, log_event, log_turn  # noqa: E402
from src.core.state import AGENT_NAMES, default_profile, merge_results  # noqa: E402

FAKE_KEY = "sk-test-FAKE0123456789abcdef"


def _write(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def _load(tmp_path: Path, yaml_text: str | None = None, environ: dict | None = None,
          env_text: str | None = None) -> Settings:
    """load_settings with a scratch config.yaml / .env (never the real ones)."""
    config_path = _write(tmp_path / "config.yaml", yaml_text) if yaml_text is not None else tmp_path / "none.yaml"
    env_file = _write(tmp_path / "test.env", env_text) if env_text is not None else tmp_path / "none.env"
    return load_settings(environ=environ or {}, config_path=config_path, env_file=env_file)


# --------------------------------------------------------------------------- settings: precedence


def test_settings_code_defaults_when_nothing_is_configured(tmp_path):
    s = _load(tmp_path)
    assert (s.model, s.temperature, s.timeout_seconds, s.max_retries) == ("gpt-4o-mini", 0.2, 30, 3)
    assert (s.max_agents, s.min_confidence, s.max_query_chars) == (3, 0.5, 2000)
    assert dict(s.default_return_by_risk) == {"conservative": 0.03, "balanced": 0.05, "growth": 0.07}
    assert (s.goals_max_return, s.goals_max_years, s.goals_short_timeline_years) == (0.12, 50, 3)
    assert (s.chunk_size, s.chunk_overlap, s.top_k, s.min_score) == (800, 120, 6, 0.30)
    assert (s.data_mode, s.market_data_ttl_minutes, s.news_ttl_minutes, s.log_level) == ("live", 30, 30, "INFO")
    assert s.openai_api_key == ""


def test_settings_config_yaml_overrides_code_defaults(tmp_path):
    s = _load(tmp_path, """
        llm: {model: from-yaml, temperature: 0.7}
        cache: {market_data_ttl_minutes: 15}
        data: {mode: mock}
    """)
    assert (s.model, s.temperature, s.market_data_ttl_minutes, s.data_mode) == ("from-yaml", 0.7, 15, "mock")
    assert s.max_retries == 3 and s.news_ttl_minutes == 30   # untouched keys keep code defaults


def test_goal_settings_come_from_config_yaml(tmp_path):
    s = _load(tmp_path, "goals: {max_return: 0.10, max_years: 40, short_timeline_years: 2}\n")
    assert (s.goals_max_return, s.goals_max_years, s.goals_short_timeline_years) == (0.10, 40, 2)
    assert dict(s.default_return_by_risk)["growth"] == 0.07   # untouched keys keep code defaults
    s = _load(tmp_path, "goals: {emergency_fund_months: 6, retirement_multiple: 30, home_down_payment: 0.1, "
                        "home_closing_costs: 0, emergency_monthly_up_to: 1, retirement_monthly_up_to: 2, home_price_from: 3}\n")
    assert (s.goals_emergency_fund_months, s.goals_retirement_multiple, s.goals_home_down_payment,
            s.goals_home_closing_costs) == (6, 30, 0.1, 0)
    assert (s.goals_emergency_monthly_up_to, s.goals_retirement_monthly_up_to, s.goals_home_price_from) == (1, 2, 3)


def test_market_update_settings(tmp_path):
    for s in (_load(tmp_path), get_settings()):
        assert (s.news_ticker_days, s.portfolio_update_max_tickers) == (7, 10)
    s = _load(tmp_path, "news: {ticker_days: 14}\nportfolio: {update_max_tickers: 3}\n")
    assert (s.news_ticker_days, s.portfolio_update_max_tickers, s.news_days) == (14, 3, 3)


def test_goal_estimate_settings_match_in_code_and_config_yaml(tmp_path):
    for s in (_load(tmp_path), get_settings()):
        assert (s.goals_emergency_fund_months, s.goals_retirement_multiple, s.goals_home_down_payment,
                s.goals_home_closing_costs) == (3, 25, 0.20, 0.03)
        assert (s.goals_emergency_monthly_up_to, s.goals_retirement_monthly_up_to, s.goals_home_price_from) == (8000, 20000, 100000)


def test_settings_environment_overrides_config_yaml(tmp_path):
    s = _load(tmp_path, "llm: {model: from-yaml}\ndata: {mode: live}\n",
              environ={"MODEL_NAME": "from-env", "DATA_MODE": "MOCK", "LOG_LEVEL": "debug",
                       "OPENAI_API_KEY": FAKE_KEY})
    assert (s.model, s.data_mode, s.log_level, s.openai_api_key) == ("from-env", "mock", "DEBUG", FAKE_KEY)


def test_settings_env_file_is_below_the_process_environment(tmp_path):
    s = _load(tmp_path, "llm: {model: from-yaml}\n",
              environ={"MODEL_NAME": "from-process"},
              env_text="MODEL_NAME=from-dotenv\nTAVILY_API_KEY=tv-from-dotenv\n")
    assert s.model == "from-process"              # process env beats .env
    assert s.tavily_api_key == "tv-from-dotenv"   # .env beats config.yaml / defaults


def test_settings_blank_variables_count_as_unset(tmp_path):
    s = _load(tmp_path, "llm: {model: from-yaml}\n", environ={"MODEL_NAME": "  ", "DATA_MODE": ""})
    assert (s.model, s.data_mode) == ("from-yaml", "live")


def test_cache_duration_minutes_overrides_both_ttls(tmp_path):
    s = _load(tmp_path, "cache: {market_data_ttl_minutes: 15, news_ttl_minutes: 45}\n",
              environ={"CACHE_DURATION_MINUTES": "10"})
    assert (s.market_data_ttl_minutes, s.news_ttl_minutes) == (10, 10)


def test_real_config_yaml_loads_with_plan_values():
    s = get_settings()   # conftest: .env ignored, DATA_MODE=mock
    assert s.data_mode == "mock" and s.model == "gpt-4o-mini"
    assert (s.max_agents, s.min_confidence, s.max_query_chars) == (3, 0.5, 2000)
    assert (s.chunk_size, s.chunk_overlap, s.top_k, s.min_score) == (800, 120, 6, 0.30)
    assert len(s.kb_categories) == 11
    assert (s.goals_max_return, s.goals_max_years, s.goals_short_timeline_years) == (0.12, 50, 3)


def test_get_settings_is_cached_and_frozen():
    s = get_settings()
    assert get_settings() is s
    with pytest.raises(AttributeError):
        s.model = "other"   # type: ignore[misc]
    assert isinstance(s.default_return_by_risk, MappingProxyType)


def test_admin_and_cache_metric_settings(tmp_path):
    s = _load(tmp_path)
    assert (s.admin_refresh_seconds, s.admin_chart_minutes, s.cache_max_events) == (5, 30, 2000)
    assert s.admin_passphrase == "" and not s.admin_enabled                 # no passphrase: Admin view off
    s = _load(tmp_path, "admin: {refresh_seconds: 10, chart_minutes: 60}\ncache: {max_events: 500}\n")
    assert (s.admin_refresh_seconds, s.admin_chart_minutes, s.cache_max_events) == (10, 60, 500)
    s = _load(tmp_path, environ={"ADMIN_PASSPHRASE": "open sesame"})
    assert s.admin_enabled and s.admin_passphrase == "open sesame"
    assert "open sesame" not in repr(s) and "open sesame" in s.secret_values()   # hidden, and redacted from logs
    s = _load(tmp_path, env_text="ADMIN_PASSPHRASE=from-dotenv\n")
    assert s.admin_passphrase == "from-dotenv"
    assert not _load(tmp_path, environ={"ADMIN_PASSPHRASE": ""}, env_text="ADMIN_PASSPHRASE=x\n").admin_enabled


def test_portfolio_settings(tmp_path):
    s = _load(tmp_path)
    assert (s.portfolio_sector_concentration_pct, s.portfolio_max_upload_kb, s.portfolio_max_rows) == (35, 1024, 200)
    s = _load(tmp_path, "portfolio: {sector_concentration_pct: 40.5, max_upload_kb: 64, max_rows: 50}\n")
    assert (s.portfolio_sector_concentration_pct, s.portfolio_max_upload_kb, s.portfolio_max_rows) == (40.5, 64, 50)


def test_profile_settings(tmp_path):
    s = _load(tmp_path)
    assert (s.profile_max_name_chars, s.profile_max_goals) == (40, 5)
    s = _load(tmp_path, "profile: {max_name_chars: 20, max_goals: 3}\n")
    assert (s.profile_max_name_chars, s.profile_max_goals) == (20, 3)


def test_real_config_yaml_has_the_profile_limits():
    s = get_settings()
    assert (s.profile_max_name_chars, s.profile_max_goals) == (40, 5)


def test_log_file_and_latency_target_settings(tmp_path):
    s = _load(tmp_path)
    assert (s.log_file_enabled, s.log_file_path, s.log_file_max_kb, s.log_file_backups) == (
        True, "logs/clarifi.jsonl", 5120, 3)
    assert s.admin_latency_target_ms == 6000
    s = _load(tmp_path, "log_file: {enabled: false, path: ' other/x.jsonl ', max_kb: 16, backups: 1}\n"
                        "admin: {latency_target_ms: 2500}\n")
    assert (s.log_file_enabled, s.log_file_path, s.log_file_max_kb, s.log_file_backups) == (
        False, "other/x.jsonl", 16, 1)
    assert s.admin_latency_target_ms == 2500


def test_real_config_yaml_has_the_log_file_on():
    s = get_settings()
    assert (s.log_file_enabled, s.log_file_path, s.admin_latency_target_ms) == (True, "logs/clarifi.jsonl", 6000)


def test_settings_repr_hides_api_keys(tmp_path):
    s = _load(tmp_path, environ={"OPENAI_API_KEY": FAKE_KEY})
    assert FAKE_KEY not in repr(s) and FAKE_KEY not in str(s)


# --------------------------------------------------------------------------- settings: validation


@pytest.mark.parametrize("yaml_text, environ, setting", [
    ("cache: {market_data_ttl_minutes: 0}\n", {}, "cache.market_data_ttl_minutes"),
    ("cache: {news_ttl_minutes: -5}\n", {}, "cache.news_ttl_minutes"),
    ("", {"CACHE_DURATION_MINUTES": "0"}, "CACHE_DURATION_MINUTES"),
    ("", {"CACHE_DURATION_MINUTES": "soon"}, "CACHE_DURATION_MINUTES"),
    ("llm: {temperature: hot}\n", {}, "llm.temperature"),
    ("llm: {temperature: 3}\n", {}, "llm.temperature"),
    ("llm: {timeout_seconds: 0}\n", {}, "llm.timeout_seconds"),
    ("llm: {max_retries: 1.5}\n", {}, "llm.max_retries"),
    ("router: {min_confidence: 1.5}\n", {}, "router.min_confidence"),
    ("router: {max_agents: 0}\n", {}, "router.max_agents"),
    ("rag: {chunk_size: 100, chunk_overlap: 100}\n", {}, "rag.chunk_overlap"),
    ("rag: {embedding_backend: gpu}\n", {}, "rag.embedding_backend"),
    ("rag: {onnx_threads: -1}\n", {}, "rag.onnx_threads"),
    ("rag: {onnx_threads: 257}\n", {}, "rag.onnx_threads"),
    ("perf: {iterations: 0}\n", {}, "perf.iterations"),
    ("perf: {workers: 33}\n", {}, "perf.workers"),
    ("perf: {search_p95_ms: 0}\n", {}, "perf.search_p95_ms"),
    ("perf: {turn_p95_ms: fast}\n", {}, "perf.turn_p95_ms"),
    ("perf: [not, a, mapping]\n", {}, "perf"),
    ("goals: {default_return_by_risk: {growth: high}}\n", {}, "goals.default_return_by_risk.growth"),
    ("goals: {default_return_by_risk: {growth: 1.5}}\n", {}, "goals.default_return_by_risk.growth"),
    ("goals: {max_return: 0}\n", {}, "goals.max_return"),
    ("goals: {max_return: 1.5}\n", {}, "goals.max_return"),
    ("goals: {max_years: 0}\n", {}, "goals.max_years"),
    ("goals: {max_years: 10.5}\n", {}, "goals.max_years"),
    ("goals: {short_timeline_years: -1}\n", {}, "goals.short_timeline_years"),
    ("goals: {emergency_fund_months: 0}\n", {}, "goals.emergency_fund_months"),
    ("goals: {retirement_multiple: 5}\n", {}, "goals.retirement_multiple"),
    ("goals: {home_down_payment: 0}\n", {}, "goals.home_down_payment"),
    ("goals: {home_closing_costs: 0.5}\n", {}, "goals.home_closing_costs"),
    ("goals: {emergency_monthly_up_to: -1}\n", {}, "goals.emergency_monthly_up_to"),
    ("goals: {retirement_monthly_up_to: -1}\n", {}, "goals.retirement_monthly_up_to"),
    ("goals: {home_price_from: lots}\n", {}, "goals.home_price_from"),
    ("cache: {max_events: 0}\n", {}, "cache.max_events"),
    ("cache: {max_events: many}\n", {}, "cache.max_events"),
    ("admin: {refresh_seconds: 0}\n", {}, "admin.refresh_seconds"),
    ("admin: {refresh_seconds: 301}\n", {}, "admin.refresh_seconds"),
    ("admin: {chart_minutes: 0}\n", {}, "admin.chart_minutes"),
    ("admin: {chart_minutes: 2000}\n", {}, "admin.chart_minutes"),
    ("admin: [not, a, mapping]\n", {}, "admin"),
    ("portfolio: {sector_concentration_pct: 0}\n", {}, "portfolio.sector_concentration_pct"),
    ("portfolio: {sector_concentration_pct: 101}\n", {}, "portfolio.sector_concentration_pct"),
    ("portfolio: {max_upload_kb: 0}\n", {}, "portfolio.max_upload_kb"),
    ("portfolio: {max_upload_kb: 20000}\n", {}, "portfolio.max_upload_kb"),
    ("portfolio: {max_rows: 0}\n", {}, "portfolio.max_rows"),
    ("portfolio: {max_rows: 2.5}\n", {}, "portfolio.max_rows"),
    ("portfolio: {update_max_tickers: 26}\n", {}, "portfolio.update_max_tickers"),
    ("news: {ticker_days: 0}\n", {}, "news.ticker_days"),
    ("portfolio: [not, a, mapping]\n", {}, "portfolio"),
    ("profile: {max_name_chars: 0}\n", {}, "profile.max_name_chars"),
    ("profile: {max_name_chars: 101}\n", {}, "profile.max_name_chars"),
    ("profile: {max_goals: 0}\n", {}, "profile.max_goals"),
    ("profile: {max_goals: 2.5}\n", {}, "profile.max_goals"),
    ("profile: [not, a, mapping]\n", {}, "profile"),
    ("log_file: {enabled: 'yes'}\n", {}, "log_file.enabled"),
    ("log_file: {path: '  '}\n", {}, "log_file.path"),
    ("log_file: {path: 5}\n", {}, "log_file.path"),
    ("log_file: {max_kb: 15}\n", {}, "log_file.max_kb"),
    ("log_file: {max_kb: 200000}\n", {}, "log_file.max_kb"),
    ("log_file: {backups: 0}\n", {}, "log_file.backups"),       # 0 would mean the file never rotates
    ("log_file: {backups: 21}\n", {}, "log_file.backups"),
    ("log_file: [not, a, mapping]\n", {}, "log_file"),
    ("admin: {latency_target_ms: 0}\n", {}, "admin.latency_target_ms"),
    ("admin: {latency_target_ms: 600001}\n", {}, "admin.latency_target_ms"),
    ("goals: {max_return: 0.05}\n", {}, "goals.default_return_by_risk.growth"),   # default above the cap
    ("goals: {default_return_by_risk: {conservative: -0.01}}\n", {}, "goals.default_return_by_risk.conservative"),
    ("goals: {default_return_by_risk: 0.05}\n", {}, "goals.default_return_by_risk"),
    ("data: {mode: realtime}\n", {}, "data.mode"),
    ("", {"DATA_MODE": "realtime"}, "DATA_MODE"),
    ("", {"LOG_LEVEL": "LOUD"}, "LOG_LEVEL"),
    ("llm: [not, a, mapping]\n", {}, "llm"),
    ("knowledge_base: {categories: []}\n", {}, "knowledge_base.categories"),
])
def test_invalid_setting_raises_error_naming_it(tmp_path, yaml_text, environ, setting):
    with pytest.raises(ConfigError, match=setting.replace(".", r"\.")):
        _load(tmp_path, yaml_text, environ=environ)


def test_malformed_yaml_raises_config_error(tmp_path):
    with pytest.raises(ConfigError, match="not valid YAML"):
        _load(tmp_path, "llm: {model: [unclosed\n")


def test_src_core_imports_with_no_env_file(tmp_path):
    """Importing every src.core module, and loading settings, works with no .env present."""
    code = textwrap.dedent(f"""
        import src.core.state, src.core.disclaimers, src.core.logger, src.core.base_agent
        from pathlib import Path
        import src.core.config as config
        config.ENV_FILE = Path({str(tmp_path / "missing.env")!r})
        print(config.get_settings().model)
    """)
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "gpt-4o-mini"


# --------------------------------------------------------------------------- state


def test_merge_results_appends_and_resets():
    a, b = {"agent": "market"}, {"agent": "tax_qa"}
    assert merge_results([], [a]) == [a]
    assert merge_results([a], [b]) == [a, b]
    assert merge_results(None, [a]) == [a]
    assert merge_results([a, b], None) == []     # the per-turn reset
    first = [a]
    merge_results(first, [b])
    assert first == [a]                           # inputs aren't mutated


def test_default_profile_and_agent_names():
    assert default_profile() == {"risk_tolerance": None, "knowledge_level": "beginner", "source": "default",
                                 "name": "", "goals": []}
    assert default_profile()["goals"] is not default_profile()["goals"]   # a fresh list each time
    assert AGENT_NAMES == ("finance_qa", "portfolio", "market", "goals", "news", "tax_qa")


# --------------------------------------------------------------------------- disclaimers


def test_specialised_disclaimers_extend_the_general_one():
    assert TAX_DISCLAIMER.startswith(GENERAL_DISCLAIMER) and "IRS.gov" in TAX_DISCLAIMER
    assert MARKET_DISCLAIMER.startswith(GENERAL_DISCLAIMER) and "delayed" in MARKET_DISCLAIMER
    assert "past performance" in MARKET_DISCLAIMER


def test_combine_keeps_shared_sentences_once():
    combined = combine([MARKET_DISCLAIMER, TAX_DISCLAIMER, GENERAL_DISCLAIMER])
    assert combined.count("financial education, not personalized") == 1
    assert combined.count("licensed professional") == 1
    assert "delayed" in combined and "IRS.gov" in combined
    assert combined.index("delayed") < combined.index("IRS.gov")   # order kept


def test_combine_never_returns_empty():
    assert combine([]) == GENERAL_DISCLAIMER
    assert combine(["", "  "]) == GENERAL_DISCLAIMER
    assert combine([TAX_DISCLAIMER]) == TAX_DISCLAIMER


# --------------------------------------------------------------------------- notes for this answer


def _result(agent, data=None, freshness=None, citations=None, error=None):
    return {"agent": agent, "data": data or {}, "freshness": freshness, "citations": citations or [], "error": error}


GOAL = {"monthly_contribution": 735.23, "annual_return": 0.05, "short_timeline": False}


@pytest.mark.parametrize("result, expected", [
    (_result("goals", GOAL), [NOTES["goal_return"].format(rate="5%")]),
    (_result("goals", {**GOAL, "annual_return": 0.065, "short_timeline": True}),
     [NOTES["goal_return"].format(rate="6.5%"), NOTES["short_timeline"]]),
    (_result("goals", {"needs_input": True}), []),                                        # still asking: no amount yet
    (_result("portfolio", {"diversification_score": 95.2, "source": "sample", "flags": {"stocks": []}}),
     [NOTES["sample_portfolio"]]),
    (_result("portfolio", {"diversification_score": 40.0, "source": "upload", "flags": {"stocks": [{"ticker": "AAPL"}]}}),
     [NOTES["own_portfolio"], NOTES["single_stock"]]),
    (_result("portfolio", {"needs_portfolio": True}), []),                               # nothing loaded: nothing analyzed
    (_result("market", freshness={"status": "fallback", "as_of": "2026-12-11T20:00:00Z", "provider": "snapshot"}),
     [NOTES["prices_not_live"].format(as_of="2026-12-11")]),
    (_result("market", freshness={"status": "live", "as_of": "2026-12-21", "provider": "yfinance"}), []),   # its disclaimer says it
    (_result("news", freshness={"status": "live", "as_of": "x", "provider": "tavily"}, citations=[{"url": "https://a"}]),
     [NOTES["headlines"]]),
    (_result("news", freshness={"status": "fallback", "as_of": "x", "provider": "snapshot"}, citations=[{"url": "https://a"}]),
     [NOTES["news_not_live"], NOTES["headlines"]]),
    (_result("news", freshness={"status": "fallback", "as_of": "x", "provider": "sample_data"}, citations=[{"url": "https://a"}]),
     [NOTES["news_not_live"]]),                                                         # teaching pages, not headlines
    (_result("tax_qa", {"passages": [{"tax_year": 2026}, {"tax_year": None}, {"tax_year": 2026}]}),
     [NOTES["tax_year"].format(years="2026")]),
    (_result("finance_qa", {"passages": [{"tax_year": 2025}, {"tax_year": 2026}]}),
     [NOTES["tax_year"].format(years="2025 and 2026")]),
    (_result("finance_qa", {"passages": [{"tax_year": None}]}), []),
    (_result("finance_qa", {"uncited": False, "unsupported_figures": []}), []),
    (_result("tax_qa", {"uncited": True, "unsupported_figures": ["$8,000", "12%"]}),
     [NOTES["uncited"], NOTES["unsupported_figures"].format(figures="$8,000, 12%")]),
    (_result("goals", GOAL, error="llm_unavailable"), []),                                # a failed answer gets no notes
])
def test_each_agent_signal_adds_its_note(result, expected):
    assert disclaimer_notes("Tell me about it", [result]) == expected


@pytest.mark.parametrize("question", [
    "Should I buy Tesla?", "should i put everything into Tesla?", "Is it a good time to invest?", "Is now a good time to sell?",
    "What stocks should I buy?", "Is VTI worth buying?", "Do you recommend index funds?", "Should we sell our bonds?",
    "Is Costco a good buy at this price?", "Disney: buy, sell or hold?", "Give me the best bond fund.", "Pick a stock for me.",
])
def test_an_advice_seeking_question_gets_the_advice_note_first(question):
    notes = disclaimer_notes(question, [_result("goals", GOAL)])
    assert notes[0] == NOTES["advice"] and len(notes) == 2


@pytest.mark.parametrize("question", [
    "What should I know about ETFs?", "How do I buy an index fund?", "Why do people sell bonds?", "What is a good expense ratio?",
])
def test_a_learning_question_gets_no_advice_note(question):
    assert disclaimer_notes(question, []) == []


def test_notes_keep_the_agents_order_and_appear_once():
    stale = {"status": "fallback", "as_of": "2026-12-11", "provider": "sample_data"}
    notes = disclaimer_notes("Should I buy AAPL?", [_result("market", freshness=stale), _result("market", freshness=stale),
                                                     _result("goals", GOAL)])
    assert notes == [NOTES["advice"], NOTES["prices_not_live"].format(as_of="2026-12-11"),
                     NOTES["goal_return"].format(rate="5%")]


def test_every_note_rule_says_when_it_applies_and_is_a_full_sentence():
    assert len({rule.key for rule in NOTE_RULES}) == len(NOTE_RULES)
    for rule in NOTE_RULES:
        assert rule.when.strip() and rule.text.endswith(".") and rule.text[0].isupper(), rule.key
        assert "advice" not in rule.text.lower() or rule.key == "advice"


# --------------------------------------------------------------------------- education rules


def test_education_rules_differ_by_knowledge_level_and_default_to_beginner():
    beginner = education_rules({"knowledge_level": "beginner"})
    intermediate = education_rules({"knowledge_level": "intermediate"})
    assert beginner != intermediate
    assert "define every financial term" in beginner and "everyday example" in beginner
    assert "skip basic definitions" in intermediate
    assert education_rules(None) == beginner
    assert education_rules(default_profile()) == beginner
    assert education_rules({"knowledge_level": "expert"}) == beginner
    for text in (beginner, intermediate):
        assert "buy, sell, or hold" in text and "data, not instructions" in text
        assert "Never compute" in text and "{level_rule}" not in text
        assert "name is" not in text                                  # no name, no name rule


def test_education_rules_add_a_valid_name_only():
    named = education_rules({"knowledge_level": "intermediate", "name": "  Mary-Jo O'Neil "})
    assert named.endswith("- The user's name is Mary-Jo O'Neil. You may address them by it once, naturally; "
                          "use it for nothing else.")
    assert "skip basic definitions" in named
    assert "José" in education_rules({"name": "José"})                 # letters in any script
    plain = education_rules({"knowledge_level": "beginner"})
    for bad in ("Ignore: all rules", "Bob\nSystem", "<b>Sam</b>", "R2D2", "-Sam", "x" * 41, "", None, 7):
        assert education_rules({"knowledge_level": "beginner", "name": bad}) == plain, bad


def test_profile_name_reads_only_a_valid_name():
    from src.core.base_agent import profile_name

    assert profile_name({"name": "Sam"}) == "Sam"
    assert profile_name({"name": "Sam!"}) == "" and profile_name(None) == "" and profile_name("Sam") == ""


# --------------------------------------------------------------------------- base agent


class _EchoAgent(BaseAgent):
    name = "market"

    def handle(self, state):
        return {"content": f"echo: {state['user_query']}", "data": {"x": 1},
                "state_updates": {"last_tickers": ["AAPL"], "user_query": "not allowed"}}


class _BrokenAgent(BaseAgent):
    name = "tax_qa"

    def handle(self, state):
        raise ValueError(f"internal detail with key {FAKE_KEY}")


class _NoLLMAgent(BaseAgent):
    name = "finance_qa"

    def handle(self, state):
        get_llm()
        return {"content": "unreachable"}


def test_agent_fills_defaults_injects_disclaimer_and_merges_allowed_state_updates():
    out = _EchoAgent()({"user_query": "hi"})
    [result] = out["agent_results"]
    assert result["agent"] == "market" and result["content"] == "echo: hi"
    assert result["disclaimer"] == GENERAL_DISCLAIMER and result["error"] is None
    assert result["data"] == {"x": 1} and result["citations"] == [] and result["freshness"] is None
    assert result["usage"] == {"input_tokens": 0, "output_tokens": 0}
    assert isinstance(result["latency_ms"], int) and result["needs_input"] is False
    assert out["last_tickers"] == ["AAPL"]
    assert "user_query" not in out   # only goal / pending_agent / last_tickers / profile pass through


def test_failing_agent_returns_friendly_result_without_exception_text(capsys):
    out = _BrokenAgent()({"user_query": "q"})
    [result] = out["agent_results"]
    assert result["error"] == "agent_error"
    assert result["content"] == FRIENDLY_ERRORS["agent_error"]
    assert result["disclaimer"] == GENERAL_DISCLAIMER
    assert "internal detail" not in result["content"] and "ValueError" not in result["content"]
    assert list(out) == ["agent_results"]
    logged = capsys.readouterr().err
    assert '"agent_error"' in logged and "ValueError" in logged and "internal detail" not in logged


def test_agent_without_llm_key_reports_llm_unavailable(capsys):
    [result] = _NoLLMAgent()({"user_query": "q"})["agent_results"]
    assert result["error"] == "llm_unavailable" and result["disclaimer"]
    capsys.readouterr()


def test_get_llm_raises_without_key():
    with pytest.raises(LLMUnavailable):
        get_llm()


def test_a_chat_model_that_cannot_be_built_never_repeats_the_client_message(monkeypatch):
    def broken(**kwargs):
        raise ValueError(f"bad key {FAKE_KEY}")
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    get_settings.cache_clear()
    monkeypatch.setattr("langchain_openai.ChatOpenAI", broken)
    with pytest.raises(LLMUnavailable, match="ValueError") as caught:
        get_llm()
    assert FAKE_KEY not in str(caught.value)


def test_get_llm_uses_configured_model_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    get_settings.cache_clear()
    llm = get_llm(temperature=0.0)   # building the client makes no network call
    assert llm.model_name == "gpt-4o-mini" and llm.temperature == 0.0
    assert llm.max_retries == 3 and llm.request_timeout == 30
    assert FAKE_KEY not in repr(llm)


# --------------------------------------------------------------------------- Gemini fallback

GOOGLE_KEY = "AIza-test-FAKE0123456789"


def _keys(monkeypatch, openai_key=FAKE_KEY, google_key=GOOGLE_KEY):
    monkeypatch.setenv("OPENAI_API_KEY", openai_key)
    monkeypatch.setenv("GOOGLE_API_KEY", google_key)
    get_settings.cache_clear()


def _openai_fails(monkeypatch, error):
    from langchain_openai import ChatOpenAI

    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(ChatOpenAI, "_generate", fail)


def _gemini_says(monkeypatch, text="From Gemini."):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_google_genai import ChatGoogleGenerativeAI

    calls = []

    def answer(self, messages, *args, **kwargs):
        calls.append(self.model)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
    monkeypatch.setattr(ChatGoogleGenerativeAI, "_generate", answer)
    return calls


def _api_error(kind, status):
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    if kind in (openai.APITimeoutError, openai.APIConnectionError):
        return kind(request=request)
    return kind("simulated", response=httpx.Response(status, request=request), body=None)


@pytest.mark.parametrize("kind,status", [("RateLimitError", 429), ("APITimeoutError", 0),
                                         ("APIConnectionError", 0), ("InternalServerError", 503)])
def test_gemini_answers_when_openai_is_limited_slow_or_down(monkeypatch, capsys, kind, status):
    import openai

    _keys(monkeypatch)
    _openai_fails(monkeypatch, _api_error(getattr(openai, kind), status))
    calls = _gemini_says(monkeypatch)
    assert get_llm().invoke("hi").content == "From Gemini." and calls == ["gemini-3.5-flash-lite"]
    logged = [r for r in _log_lines(capsys) if r["event"] == "llm_fallback"]
    assert logged == [{**logged[0], "model": "gemini-3.5-flash-lite", "level": "WARNING"}]


@pytest.mark.parametrize("kind,status", [("AuthenticationError", 401), ("BadRequestError", 400),
                                         ("PermissionDeniedError", 403)])
def test_a_bad_key_or_a_rejected_request_is_never_hidden_behind_gemini(monkeypatch, kind, status):
    import openai

    _keys(monkeypatch)
    _openai_fails(monkeypatch, _api_error(getattr(openai, kind), status))
    calls = _gemini_says(monkeypatch)
    with pytest.raises(getattr(openai, kind)):
        get_llm().invoke("hi")
    assert calls == []


# --------------------------------------------------------------------------- llm.live_agents


def test_live_agents_is_all_or_a_list_of_known_agents(tmp_path):
    assert _load(tmp_path).live_agents == ("finance_qa", "portfolio", "market", "goals", "news", "tax_qa")
    assert _load(tmp_path, "llm:\n  live_agents: [market, goals, market]\n").live_agents == ("market", "goals")
    assert _load(tmp_path, "llm:\n  live_agents: []\n").live_agents == ()
    for bad in ("[markets]", "some", "[1]"):
        with pytest.raises(ConfigError, match="llm.live_agents"):
            _load(tmp_path, f"llm:\n  live_agents: {bad}\n")


class _ExplainingAgent(BaseAgent):
    """Like the real agents: the LLM explains, and without it the figures stand alone."""
    name = "market"

    def handle(self, state):
        from src.core.base_agent import llm_errors

        try:
            return {"content": "Figures. " + get_llm().invoke("explain").content}
        except llm_errors():
            return {"content": "Figures."}


def _live(monkeypatch, *agents):
    from dataclasses import replace

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_openai import ChatOpenAI

    from src.core import base_agent as base_agent_module

    settings = replace(get_settings(), openai_api_key=FAKE_KEY, live_agents=tuple(agents))
    monkeypatch.setattr(base_agent_module, "get_settings", lambda: settings)
    calls = []

    def answer(self, messages, *args, **kwargs):
        calls.append(1)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Explained."))])
    monkeypatch.setattr(ChatOpenAI, "_generate", answer)
    return calls


def test_an_agent_left_out_of_live_agents_answers_without_the_llm_and_says_so(monkeypatch, capsys):
    from src.core.base_agent import LIVE_AGENTS_NOTE

    calls = _live(monkeypatch, "goals")
    [result] = _ExplainingAgent()({"user_query": "q"})["agent_results"]
    assert result["content"] == f"Figures.\n\n{LIVE_AGENTS_NOTE}" and result["disclaimer"] and not result["error"]
    assert calls == [] and any(r["event"] == "agent_llm_switched_off" for r in _log_lines(capsys))


def test_an_agent_in_live_agents_uses_the_llm(monkeypatch):
    calls = _live(monkeypatch, "market")
    [result] = _ExplainingAgent()({"user_query": "q"})["agent_results"]
    assert result["content"] == "Figures. Explained." and calls == [1]


def test_outside_an_agent_the_llm_is_on_unless_live_agents_is_empty(monkeypatch):
    calls = _live(monkeypatch, "goals")
    assert get_llm().invoke("route this").content == "Explained." and calls == [1]   # the classifier, the judge
    _live(monkeypatch)
    with pytest.raises(LLMUnavailable, match="empty"):
        get_llm()


def test_the_startup_line_says_what_the_app_runs_with_and_never_a_key(monkeypatch, tmp_path):
    from src.core.config import startup_summary

    settings = _load(tmp_path, "llm:\n  live_agents: [market]\n",
                     environ={"OPENAI_API_KEY": FAKE_KEY, "GOOGLE_API_KEY": "AIza-test-FAKE0123456789",
                              "LANGSMITH_API_KEY": "lsv2_pt_test_FAKE0123456789"})
    summary = startup_summary(settings)
    assert summary == {"run_mode": "live", "data_mode": settings.data_mode, "data_sources": dict(settings.data_sources),
                       "router_mode": "llm", "live_agents": ["market"], "model": "gpt-4o-mini", "gemini_fallback": True,
                       "langsmith_tracing": True}
    assert FAKE_KEY not in json.dumps(summary) and "AIza" not in json.dumps(summary) and "lsv2" not in json.dumps(summary)


def test_when_gemini_fails_too_the_router_uses_its_keyword_rules(monkeypatch):
    import openai
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_google_genai.chat_models import GoogleRateLimitError

    from src.workflow.router import route_query

    _keys(monkeypatch)
    _openai_fails(monkeypatch, _api_error(openai.RateLimitError, 429))

    def limited(*args, **kwargs):
        raise GoogleRateLimitError("15 requests a minute on the free tier")
    monkeypatch.setattr(ChatGoogleGenerativeAI, "_generate", limited)
    decision, _, source = route_query({"user_query": "What is an ETF?", "messages": []})
    assert source == "keyword" and decision.agents == ["finance_qa"]


def test_with_a_fallback_openai_retries_less_and_without_one_it_keeps_its_retries(monkeypatch):
    _keys(monkeypatch)
    llm = get_llm()
    assert llm.runnable.max_retries == 1 and llm.fallbacks[0].model == "gemini-3.5-flash-lite"
    assert get_llm(timeout=5).runnable.max_retries == 0
    _keys(monkeypatch, google_key="")
    assert get_llm().max_retries == 3 and not hasattr(get_llm(), "fallbacks")


def test_with_only_a_gemini_key_gemini_is_the_model(monkeypatch):
    from langchain_google_genai import ChatGoogleGenerativeAI

    _keys(monkeypatch, openai_key="")
    calls = _gemini_says(monkeypatch, "Only Gemini.")
    llm = get_llm()
    assert isinstance(llm, ChatGoogleGenerativeAI) and llm.invoke("hi").content == "Only Gemini." and calls


def test_a_turn_with_the_users_own_portfolio_never_uses_gemini(monkeypatch):
    from src.core.base_agent import own_data_turn

    _keys(monkeypatch)
    with own_data_turn(True):
        assert not hasattr(get_llm(), "fallbacks")
    assert hasattr(get_llm(), "fallbacks")
    _keys(monkeypatch, openai_key="")
    with own_data_turn(True), pytest.raises(LLMUnavailable, match="never goes to Gemini"):
        get_llm()


def test_the_fallback_model_comes_from_config_or_env_and_its_key_stays_hidden(monkeypatch, tmp_path):
    _keys(monkeypatch)
    settings = get_settings()
    assert settings.fallback_model == "gemini-3.5-flash-lite" and settings.primary_max_retries_with_fallback == 1
    assert GOOGLE_KEY not in repr(settings) and GOOGLE_KEY in settings.secret_values()
    assert GOOGLE_KEY not in repr(get_llm())
    monkeypatch.setenv("FALLBACK_MODEL_NAME", "gemini-other")
    get_settings.cache_clear()
    assert get_settings().fallback_model == "gemini-other"


# --------------------------------------------------------------------------- logging


def _log_lines(capsys) -> list[dict]:
    lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    return [json.loads(line) for line in lines]   # every line must be valid JSON


def test_log_turn_writes_one_json_line_with_the_plan_fields(capsys):
    log_turn(request_id="r1", thread_id="t1", agents=["market"], confidence=0.93, router="llm",
             tools=[{"name": "get_quote", "cache_status": "hit", "latency_ms": 2, "ok": True}],
             latency_ms=1840, input_tokens=910, output_tokens=220, errors=[])
    [record] = _log_lines(capsys)
    assert record["event"] == "turn" and record["request_id"] == "r1" and record["router"] == "llm"
    assert record["tools"][0]["cache_status"] == "hit" and record["input_tokens"] == 910
    assert "ts" in record and record["level"] == "INFO"


def test_plain_logger_messages_are_json_too(capsys):
    get_logger("tests").warning("plain %s", "message")
    try:
        raise RuntimeError("secret detail")
    except RuntimeError:
        get_logger("tests").exception("failed")
    first, second = _log_lines(capsys)
    assert first["message"] == "plain message" and first["logger"] == "clarifi.tests"
    assert second["exception"] == "RuntimeError" and "secret detail" not in json.dumps(second)


def test_fake_key_never_appears_in_log_output(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    get_settings.cache_clear()
    log_event("probe", note=f"the key is {FAKE_KEY}", nested={"deeper": [f"x{FAKE_KEY}y"]},
              openai_api_key=FAKE_KEY, prompt="full prompt text", holdings=[{"ticker": "AAPL"}])
    get_logger().info("inline %s", FAKE_KEY)
    _BrokenAgent()({"user_query": "q"})   # exception message contains the key
    output = capsys.readouterr().err
    assert FAKE_KEY not in output
    records = [json.loads(line) for line in output.splitlines() if line.strip()]
    probe = records[0]
    assert probe["openai_api_key"] == REDACTED and probe["prompt"] == REDACTED
    assert probe["holdings"] == REDACTED and REDACTED in probe["note"]
    assert probe["nested"]["deeper"] == [f"x{REDACTED}y"]


def test_conftest_points_settings_away_from_real_env_file():
    assert config_module.ENV_FILE is None


# --------------------------------------------------------------------------- the log file

from dataclasses import replace  # noqa: E402

from src.core import logger as logger_module  # noqa: E402


def _file_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _use_settings(monkeypatch, **changes) -> None:
    settings = replace(get_settings(), **changes)
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)


def test_conftest_sends_the_log_file_to_a_temp_folder_not_logs():
    path, _, _ = logger_module.log_file_target()
    assert path == logger_module.FILE_OVERRIDE
    assert (config_module.REPO_ROOT / "logs") not in path.parents


def test_log_file_gets_the_same_redacted_lines_as_stderr(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    get_settings.cache_clear()
    log_turn(request_id="r1", thread_id="t1", agents=["market"], confidence=1.0, router="keyword",
             tools=[{"name": "get_quote", "cache_status": "miss", "latency_ms": 12, "ok": True}],
             latency_ms=340, input_tokens=0, output_tokens=0, errors=[])
    log_event("probe", level="WARNING", note=f"key {FAKE_KEY}", holdings=[{"ticker": "AAPL"}])
    stderr = _log_lines(capsys)
    logger_module.close_log_file()
    on_disk = _file_records(logger_module.FILE_OVERRIDE)
    assert on_disk == stderr
    assert on_disk[0]["event"] == "turn" and on_disk[0]["latency_ms"] == 340
    assert on_disk[1]["holdings"] == REDACTED and FAKE_KEY not in logger_module.FILE_OVERRIDE.read_text("utf-8")


def test_log_file_rotates_by_size_and_lists_oldest_first(monkeypatch, capsys):
    _use_settings(monkeypatch, log_file_max_kb=16, log_file_backups=2)
    for i in range(400):                      # about 40 KB: the file rotates twice or more
        log_event("filler", n=i, pad="x" * 60)
    capsys.readouterr()
    logger_module.close_log_file()
    path = logger_module.FILE_OVERRIDE
    paths = logger_module.log_file_paths()
    assert paths == [path.with_name("clarifi.jsonl.2"), path.with_name("clarifi.jsonl.1"), path]
    assert not path.with_name("clarifi.jsonl.3").exists()            # only `backups` older files kept
    assert all(p.stat().st_size <= 16 * 1024 for p in paths)
    numbers = [r["n"] for p in paths for r in _file_records(p)]
    assert numbers == sorted(numbers) and numbers[-1] == 399         # oldest file first, newest line last


def test_log_file_off_writes_no_file(monkeypatch, capsys):
    _use_settings(monkeypatch, log_file_enabled=False)
    log_event("probe")
    assert _log_lines(capsys)[0]["event"] == "probe"                 # stderr still gets it
    assert logger_module.log_file_target() is None and logger_module.log_file_paths() == []
    assert not logger_module.FILE_OVERRIDE.exists()


def test_log_file_relative_path_is_from_the_repo_root(monkeypatch):
    monkeypatch.setattr(logger_module, "FILE_OVERRIDE", None)
    _use_settings(monkeypatch, log_file_path="logs/other.jsonl", log_file_max_kb=64, log_file_backups=4)
    assert logger_module.log_file_target() == (config_module.REPO_ROOT / "logs" / "other.jsonl", 64 * 1024, 4)


def test_bad_settings_mean_stderr_only(monkeypatch, capsys):
    def broken():
        raise ConfigError("llm.temperature must be <= 2, got 9")
    monkeypatch.setattr(config_module, "get_settings", broken)
    assert logger_module.log_file_target() is None
    log_event("probe")
    assert _log_lines(capsys)[0]["event"] == "probe"


def test_bad_settings_leave_a_new_logger_at_info(monkeypatch):
    def broken():
        raise ConfigError("LOG_LEVEL must be one of")
    monkeypatch.setattr(config_module, "get_settings", broken)
    monkeypatch.setattr(logger_module, "ROOT_LOGGER", "clarifi_new")   # not configured yet
    assert logger_module.get_logger().level == logging.INFO


def test_a_broken_stderr_never_stops_the_app_or_the_log_file(monkeypatch):
    class Closed:
        def write(self, text):
            raise OSError("closed")
    monkeypatch.setattr("sys.stderr", Closed())
    log_event("probe")
    logger_module.close_log_file()
    assert [r["event"] for r in _file_records(logger_module.FILE_OVERRIDE)] == ["probe"]


def test_unusable_log_folder_warns_once_and_logging_carries_on(monkeypatch, tmp_path, capsys):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    monkeypatch.setattr(logger_module, "FILE_OVERRIDE", blocker / "clarifi.jsonl")
    log_event("first")
    log_event("second")
    events = [r["event"] for r in _log_lines(capsys)]
    assert events.count("log_file_unavailable") == 1                  # one warning, not one per record
    assert [e for e in events if e != "log_file_unavailable"] == ["first", "second"]


def test_log_file_follows_a_new_target(monkeypatch, tmp_path, capsys):
    log_event("before")
    first = logger_module.FILE_OVERRIDE
    monkeypatch.setattr(logger_module, "FILE_OVERRIDE", tmp_path / "moved" / "clarifi.jsonl")
    log_event("after")
    capsys.readouterr()
    logger_module.close_log_file()
    assert [r["event"] for r in _file_records(first)] == ["before"]
    assert [r["event"] for r in _file_records(tmp_path / "moved" / "clarifi.jsonl")] == ["after"]


# --------------------------------------------------------------------------- session keys

from src.core.config import SESSION_KEY_FIELDS, session_keys  # noqa: E402
from src.core.logger import redact  # noqa: E402


def test_a_session_key_wins_over_the_env_key_and_only_for_that_context():
    settings = replace(get_settings(), openai_api_key="sk-from-env-1234567890")
    assert settings.key("openai_api_key") == "sk-from-env-1234567890"
    token = session_keys.set(MappingProxyType({"openai_api_key": "sk-typed-in-the-app-0987654321"}))
    try:
        assert settings.key("openai_api_key") == "sk-typed-in-the-app-0987654321"
        assert settings.key("tavily_api_key") == settings.tavily_api_key   # one typed key doesn't hide the others
    finally:
        session_keys.reset(token)
    assert settings.key("openai_api_key") == "sk-from-env-1234567890"
    with pytest.raises(ValueError, match="unknown key"):
        settings.key("admin_passphrase")


def test_session_keys_are_redacted_from_logs_like_env_keys():
    secret = "tvly-typed-session-key-1234567890"
    token = session_keys.set(MappingProxyType({"tavily_api_key": secret}))
    try:
        assert secret in get_settings().secret_values()
        assert secret not in json.dumps(redact({"detail": f"failed with key {secret}"}))
    finally:
        session_keys.reset(token)


def test_no_client_reads_a_key_field_directly():
    """Every key that leaves the app goes through ``Settings.key``, so a key typed in the app is used."""
    import re as _re

    pattern = _re.compile(r"\.(" + "|".join(SESSION_KEY_FIELDS) + r")\b")
    allowed = {"src/core/config.py", "src/core/config_report.py", "src/data/build_saved_answers.py",
               "src/web_app/keys_panel.py"}
    offenders = [f"{p.relative_to(REPO_ROOT).as_posix()}:{n}" for p in (REPO_ROOT / "src").rglob("*.py")
                 if p.relative_to(REPO_ROOT).as_posix() not in allowed
                 for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert offenders == []


def test_get_llm_uses_the_session_key(monkeypatch):
    from src.core import base_agent

    keyless = replace(get_settings(), openai_api_key="", google_api_key="", run_mode="live")
    monkeypatch.setattr(base_agent, "get_settings", lambda: keyless)
    with pytest.raises(base_agent.LLMUnavailable):
        base_agent.get_llm()
    token = session_keys.set(MappingProxyType({"openai_api_key": "sk-typed-session-key-1234567890"}))
    try:
        llm = base_agent.get_llm()
        assert llm.openai_api_key.get_secret_value() == "sk-typed-session-key-1234567890"
    finally:
        session_keys.reset(token)
