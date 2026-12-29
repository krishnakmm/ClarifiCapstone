"""App settings.

Precedence, highest first: **environment variable or ``.env`` → ``config.yaml`` → code default.**
A variable already set in the process environment wins over the same name in ``.env``.
``CACHE_DURATION_MINUTES``, when set, overrides both cache TTLs from ``config.yaml``.
``data.sources.<name>`` overrides the data mode for one source, except that ``DATA_MODE=mock`` in the
environment forces mock for every source (see :meth:`Settings.source_mode`).

The ``.env`` file is only ever *loaded* here, into memory: this module never writes it, and
``Settings`` hides the API keys from its ``repr`` so they can't leak into logs or tracebacks.
Nothing is loaded at import time; call :func:`get_settings`.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml
from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH: Path = REPO_ROOT / "config.yaml"
# Set to None (tests do) to ignore .env entirely.
ENV_FILE: Path | None = REPO_ROOT / ".env"

DATA_MODES = ("live", "mock")
EMBEDDING_BACKENDS = ("auto", "onnx", "sentence-transformers")
RUN_MODES = ("live", "saved", "offline")
ROUTER_MODES = ("llm", "keyword")
DATA_SOURCES = ("market", "news")   # names accepted under data.sources
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
RISK_LEVELS = ("conservative", "balanced", "growth")

# Code defaults: the lowest level of the precedence chain. Same shape as config.yaml.
DEFAULTS: dict[str, Any] = {
    "run_mode": "live",
    "cache": {"market_data_ttl_minutes": 30, "news_ttl_minutes": 30, "max_events": 2000},
    "knowledge_base": {
        "categories": [
            "Investing Basics",
            "Stocks",
            "Bonds",
            "ETFs & Mutual Funds",
            "Risk & Diversification",
            "Portfolio Management",
            "Market Analysis",
            "Goal Planning",
            "Personal Finance Basics",
            "Retirement Accounts",
            "Investment Taxes",
        ]
    },
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "llm": {"model": "gpt-4o-mini", "temperature": 0.2, "timeout_seconds": 30, "max_retries": 3,
            "fallback_model": "gemini-3.5-flash-lite", "primary_max_retries_with_fallback": 1, "live_agents": "all"},
    "router": {"mode": "llm", "max_agents": 3, "min_confidence": 0.5, "max_query_chars": 2000,
               "max_messages_per_minute": 20},
    "evaluation": {"enabled": True, "timeout_seconds": 10},
    "moderation": {"enabled": True, "timeout_seconds": 3},
    "goals": {
        "default_return_by_risk": {"conservative": 0.03, "balanced": 0.05, "growth": 0.07},
        "max_return": 0.12,
        "max_years": 50,
        "short_timeline_years": 3,
        "emergency_fund_months": 3,
        "retirement_multiple": 25,
        "home_down_payment": 0.20,
        "home_closing_costs": 0.03,
        "emergency_monthly_up_to": 8000,
        "retirement_monthly_up_to": 20000,
        "home_price_from": 100000,
    },
    "rag": {"chunk_size": 800, "chunk_overlap": 120, "top_k": 6, "min_score": 0.30,
            "index_dir": "src/rag/vector_store", "embed_batch_size": 32, "query_rewrite": True, "history_turns": 3,
            "candidate_pool": 20, "mmr_lambda": 0.7, "max_per_article": 2, "context_window": 1, "hybrid": False,
            "rrf_k": 60, "embedding_backend": "auto", "onnx_threads": 0},
    "data": {"mode": "live", "sources": {"market": None, "news": None}},   # None: follow data.mode
    "market": {
        "timeout_seconds": 10,
        "alpha_vantage_per_minute": 5,
        "alpha_vantage_per_day": 25,
        "max_tickers": 3,
    },
    "news": {"timeout_seconds": 10, "max_results": 5, "days": 3, "ticker_days": 7},
    "log_level": "INFO",
    "log_file": {"enabled": True, "path": "logs/clarifi.jsonl", "max_kb": 5120, "backups": 3},
    "config_report": {"on_startup": True, "path": "docs/config-report.html"},
    "admin": {"refresh_seconds": 5, "chart_minutes": 30, "latency_target_ms": 6000},
    "portfolio": {"sector_concentration_pct": 35, "max_upload_kb": 1024, "max_rows": 200, "update_max_tickers": 10},
    "profile": {"max_name_chars": 40, "max_goals": 5},
    "observability": {"langsmith_project": "clarifi", "sample_rate": 1.0, "run_modes": ["live"],
                      "prices_per_million_tokens": {}},
    "perf": {"iterations": 20, "workers": 4, "search_p95_ms": 50, "turn_p95_ms": 250},
}


class ConfigError(ValueError):
    """A setting is missing, malformed, or out of range. The message names the setting."""


# Keys a visitor typed in the app's key panel, for their browser session only. The app sets this at the start
# of every script run; graph nodes running side by side get a copy of it. Never written to os.environ or disk.
SESSION_KEY_FIELDS = ("openai_api_key", "google_api_key", "alpha_vantage_api_key", "tavily_api_key")
session_keys: ContextVar[Mapping[str, str]] = ContextVar("session_keys", default=MappingProxyType({}))


@dataclass(frozen=True)
class Settings:
    # Secrets: from the environment / .env only. Hidden from repr.
    openai_api_key: str = field(default="", repr=False)
    alpha_vantage_api_key: str = field(default="", repr=False)
    tavily_api_key: str = field(default="", repr=False)
    google_api_key: str = field(default="", repr=False)    # Gemini, the fallback LLM
    admin_passphrase: str = field(default="", repr=False)   # ADMIN_PASSPHRASE; empty: the Admin view is off
    # LANGSMITH_API_KEY, from .env only (never the key panel): empty turns LangSmith tracing off
    langsmith_api_key: str = field(default="", repr=False)

    # live | saved (offline data; an LLM answer is saved once, then reused) | offline (no calls at all)
    run_mode: str = "live"
    # llm
    model: str = "gpt-4o-mini"
    temperature: float = 0.2
    timeout_seconds: float = 30
    max_retries: int = 3
    fallback_model: str = "gemini-3.5-flash-lite"        # FALLBACK_MODEL_NAME overrides it
    primary_max_retries_with_fallback: int = 1      # OpenAI's retries when Gemini can take over
    # Agents that may call the LLM; the others answer without it. Empty: no LLM at all, not even the router.
    live_agents: tuple[str, ...] = ("finance_qa", "portfolio", "market", "goals", "news", "tax_qa")
    # router
    router_mode: str = "llm"   # llm | keyword (no LLM call to choose the agent)
    max_agents: int = 3
    min_confidence: float = 0.5
    max_query_chars: int = 2000
    max_messages_per_minute: int = 20   # per conversation, button presses included
    # evaluation: an LLM checks each Chat answer before it's shown
    evaluation_enabled: bool = True
    evaluation_timeout_seconds: float = 10
    # moderation: OpenAI's free safety check on typed messages
    moderation_enabled: bool = True
    moderation_timeout_seconds: float = 3
    # goals
    default_return_by_risk: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType(dict(DEFAULTS["goals"]["default_return_by_risk"]))
    )
    goals_max_return: float = 0.12        # a stated return above this is rejected
    goals_max_years: int = 50             # longest timeline Goal Planning accepts
    goals_short_timeline_years: float = 3   # below this, answers add a caution note
    goals_emergency_fund_months: int = 3       # estimating a target in chat
    goals_retirement_multiple: int = 25
    goals_home_down_payment: float = 0.20
    goals_home_closing_costs: float = 0.03
    goals_emergency_monthly_up_to: float = 8000     # how a plain amount is read
    goals_retirement_monthly_up_to: float = 20000
    goals_home_price_from: float = 100000
    # rag
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 6
    min_score: float = 0.30
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    index_dir: str = "src/rag/vector_store"   # built FAISS index (gitignored); relative to the repo root
    embed_batch_size: int = 32            # texts per embedding batch while building the index
    rag_query_rewrite: bool = True        # rewrite a follow-up into a standalone question before searching
    rag_history_turns: int = 3            # earlier exchanges the rewrite sees
    rag_candidate_pool: int = 20          # passages gathered before variety and fusion pick top_k
    rag_mmr_lambda: float = 0.7           # maximal marginal relevance: 1 = relevance only, lower = more variety
    rag_max_per_article: int = 2          # at most this many passages from one article; 0 = no cap
    rag_context_window: int = 1           # neighbouring passages of the same section sent to the LLM, each side
    rag_hybrid: bool = False              # also rank by BM25 keywords and merge by reciprocal rank fusion
    rag_rrf_k: int = 60                   # the fusion's k
    embedding_backend: str = "auto"       # auto (ONNX when onnxruntime is installed) | onnx | sentence-transformers
    rag_onnx_threads: int = 0             # threads per ONNX embedding call; 0 lets onnxruntime pick
    kb_categories: tuple[str, ...] = tuple(DEFAULTS["knowledge_base"]["categories"])
    # data and cache
    data_mode: str = "live"
    # Effective mode per source after precedence; read it through source_mode().
    data_sources: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType(dict.fromkeys(DATA_SOURCES, "live"))
    )
    market_data_ttl_minutes: int = 30
    news_ttl_minutes: int = 30
    cache_max_events: int = 2000          # recent cache events kept per cache, for the Admin view's charts
    # market data client (src/data/market_api.py)
    market_timeout_seconds: float = 10
    alpha_vantage_per_minute: int = 5
    alpha_vantage_per_day: int = 25
    market_max_tickers: int = 3
    # news client (src/data/news_api.py)
    news_timeout_seconds: float = 10
    news_max_results: int = 5
    news_days: int = 3
    news_ticker_days: int = 7             # for news about one ticker
    # logging
    log_level: str = "INFO"
    log_file_enabled: bool = True         # also write every log line to a rotating JSON-lines file
    log_file_path: str = "logs/clarifi.jsonl"   # relative paths are from the repo root
    log_file_max_kb: int = 5120           # rotate when the file reaches this size
    log_file_backups: int = 3             # rotated files kept (clarifi.jsonl.1, .2, ...)
    # config report (src/core/config_report.py)
    config_report_on_startup: bool = True
    config_report_path: str = "docs/config-report.html"   # relative paths are from the repo root
    # Admin view (src/web_app/admin.py)
    admin_refresh_seconds: int = 5        # how often the cache dashboard refreshes
    admin_chart_minutes: int = 30         # how far back its charts reach
    admin_latency_target_ms: int = 6000   # the Metrics view's latency target line
    # portfolio analysis (src/agents/portfolio.py)
    portfolio_sector_concentration_pct: float = 35   # a sector above this share of the equity is flagged
    portfolio_max_upload_kb: int = 1024   # largest portfolio file accepted
    portfolio_max_rows: int = 200         # most holdings in one portfolio file
    portfolio_update_max_tickers: int = 10   # most holdings in one market update
    # user profile (src/web_app/profile_tab.py)
    profile_max_name_chars: int = 40      # longest name accepted
    profile_max_goals: int = 5            # most goals in the list
    # observability (src/workflow/observability.py)
    langsmith_project: str = "clarifi"    # LANGSMITH_PROJECT overrides it
    trace_sample_rate: float = 1.0        # share of graph runs traced, when LANGSMITH_API_KEY is set
    trace_run_modes: tuple[str, ...] = ("live",)   # run modes that are traced
    # USD per million tokens, by model: {"gpt-4o-mini": {"input": 0.15, "output": 0.6}}. A model not listed has no cost.
    token_prices: Mapping[str, Mapping[str, float]] = field(default_factory=lambda: MappingProxyType({}))
    # performance tests, tests/perf/; pytest -m perf
    perf_iterations: int = 20             # timed calls per measurement
    perf_workers: int = 4                 # parallel workers for the concurrent-turns test
    perf_search_p95_ms: float = 50        # knowledge-base search budget, 95th percentile
    perf_turn_p95_ms: float = 250         # a whole Chat turn's budget without the LLM, 95th percentile

    def source_mode(self, name: str) -> str:
        """``live`` or ``mock`` for one data source (``market`` or ``news``). Every client asks here."""
        if name not in DATA_SOURCES:
            raise ValueError(f"unknown data source {name!r}; expected one of {', '.join(DATA_SOURCES)}")
        return self.data_sources.get(name, self.data_mode)

    def key(self, name: str) -> str:
        """An API key, by field name (one of ``SESSION_KEY_FIELDS``): the one typed in this browser session if
        there is one, else the one from ``.env``. Every client that sends a key asks here."""
        if name not in SESSION_KEY_FIELDS:
            raise ValueError(f"unknown key {name!r}; expected one of {', '.join(SESSION_KEY_FIELDS)}")
        return session_keys.get().get(name) or getattr(self, name)

    def secret_values(self) -> tuple[str, ...]:
        """The non-empty API key values, for log redaction: ``.env``'s and this session's own."""
        keys = (self.openai_api_key, self.alpha_vantage_api_key, self.tavily_api_key, self.google_api_key,
                self.admin_passphrase, self.langsmith_api_key, *session_keys.get().values())
        return tuple(k for k in keys if k)

    @property
    def admin_enabled(self) -> bool:
        """The Admin view exists only when a passphrase is set."""
        return bool(self.admin_passphrase)


# --------------------------------------------------------------------------- loading


def _deep_merge(base: dict, override: Mapping) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name} is not valid YAML: {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} must be a mapping of sections, got {type(data).__name__}")
    return data


def _read_env_file(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def _number(name: str, value: Any, kind: type, *, low=None, high=None, low_inclusive=True):
    """Coerce ``value`` to int/float and range-check it, naming ``name`` in any error."""
    if isinstance(value, bool):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    try:
        number = kind(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a {kind.__name__}, got {value!r}") from None
    if kind is int and isinstance(value, float) and not value.is_integer():
        raise ConfigError(f"{name} must be a whole number, got {value!r}")
    if low is not None and (number < low if low_inclusive else number <= low):
        op = ">=" if low_inclusive else ">"
        raise ConfigError(f"{name} must be {op} {low}, got {value!r}")
    if high is not None and number > high:
        raise ConfigError(f"{name} must be <= {high}, got {value!r}")
    return number


def _section(cfg: dict, name: str) -> dict:
    value = cfg.get(name)
    if not isinstance(value, Mapping):
        raise ConfigError(f"{name} must be a mapping in config.yaml, got {value!r}")
    return dict(value)


def _live_agents(value: Any) -> tuple[str, ...]:
    """``llm.live_agents``: ``all``, or a list of agent names."""
    from src.core.state import AGENT_NAMES   # state imports LangChain, so only when settings load

    if value == "all":
        return tuple(AGENT_NAMES)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"llm.live_agents must be 'all' or a list of agent names, got {value!r}")
    unknown = [v for v in value if v not in AGENT_NAMES]
    if unknown:
        raise ConfigError(f"llm.live_agents has unknown agent(s) {', '.join(map(repr, unknown))}; "
                          f"use 'all' or names from: {', '.join(AGENT_NAMES)}")
    return tuple(dict.fromkeys(value))


def startup_summary(settings: Settings) -> dict[str, Any]:
    """What the app runs with, for one log line at startup. Never a key: only whether one is set."""
    return {
        "run_mode": settings.run_mode,
        "data_mode": settings.data_mode,
        "data_sources": dict(settings.data_sources),
        "router_mode": settings.router_mode,
        "live_agents": list(settings.live_agents),
        "model": settings.model,
        "gemini_fallback": bool(settings.google_api_key),
        "langsmith_tracing": bool(settings.langsmith_api_key),
    }


class _Values:
    """Reads settings from the merged config by dotted name (``rag.top_k``), checking each one. An error names the setting."""

    def __init__(self, cfg: dict):
        self._cfg = {name: _section(cfg, name) if isinstance(default, Mapping) else cfg.get(name)
                     for name, default in DEFAULTS.items()}

    def get(self, name: str) -> Any:
        section, _, key = name.rpartition(".")
        return (self._cfg[section] if section else self._cfg).get(key)

    def number(self, name: str, kind: type, **limits: Any):
        return _number(name, self.get(name), kind, **limits)

    def flag(self, name: str) -> bool:
        value = self.get(name)
        if not isinstance(value, bool):
            raise ConfigError(f"{name} must be true or false, got {value!r}")
        return value

    def text(self, name: str, override: str | None = None, what: str = "a non-empty string") -> str:
        """The setting without outer spaces; ``override`` (an environment variable's value) wins when set."""
        value = override or self.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{name} must be {what}, got {value!r}")
        return value.strip()


def _default_returns(conf: _Values, max_return: float) -> dict[str, float]:
    """``goals.default_return_by_risk``: one yearly return per risk level, from 0 to ``goals.max_return``."""
    name = "goals.default_return_by_risk"
    returns = conf.get(name)
    if not isinstance(returns, Mapping):
        raise ConfigError(f"{name} must be a mapping, got {returns!r}")
    checked = {r: _number(f"{name}.{r}", returns[r], float, low=-1, high=1) for r in RISK_LEVELS}
    for r, value in checked.items():
        if not 0 <= value <= max_return:
            raise ConfigError(f"{name}.{r} must be between 0 and goals.max_return ({max_return}), got {value!r}")
    return checked


def _data_sources(sources: Any, data_mode: str, force_mock: bool) -> dict[str, str]:
    """live or mock for each data source: its own switch in ``data.sources``, else ``data_mode``."""
    sources = {} if sources is None else sources
    if not isinstance(sources, Mapping):
        raise ConfigError(f"data.sources must be a mapping of source: live|mock, got {sources!r}")
    unknown = [k for k in sources if k not in DATA_SOURCES]
    if unknown:
        raise ConfigError(f"data.sources.{unknown[0]} isn't a data source; expected one of {', '.join(DATA_SOURCES)}")
    modes = {}
    for name in DATA_SOURCES:
        mode = data_mode if sources.get(name) is None else str(sources[name]).strip().lower()
        if mode not in DATA_MODES:
            raise ConfigError(f"data.sources.{name} must be one of {', '.join(DATA_MODES)}, got {sources[name]!r}")
        modes[name] = "mock" if force_mock else mode
    return modes


def _token_prices(prices: Any) -> dict[str, Mapping[str, float]]:
    """``observability.prices_per_million_tokens``: each model's input and output price."""
    section = "observability.prices_per_million_tokens"
    prices = {} if prices is None else prices
    if not isinstance(prices, Mapping):
        raise ConfigError(f"{section} must be a mapping of model: {{input, output}}, got {prices!r}")
    checked: dict[str, Mapping[str, float]] = {}
    for name, price in prices.items():
        if not isinstance(price, Mapping) or set(price) != {"input", "output"}:
            raise ConfigError(f"{section}.{name} must have input and output, got {price!r}")
        checked[str(name)] = MappingProxyType(
            {part: _number(f"{section}.{name}.{part}", price[part], float, low=0) for part in ("input", "output")})
    return checked


def load_settings(
    environ: Mapping[str, str] | None = None,
    config_path: Path | None = None,
    env_file: Path | None = None,
) -> Settings:
    """Build ``Settings`` from the three levels. Uncached; :func:`get_settings` caches it.

    ``environ`` defaults to ``os.environ``; ``config_path`` and ``env_file`` default to the
    module-level ``CONFIG_PATH`` and ``ENV_FILE``.
    """
    environ = os.environ if environ is None else environ
    config_path = CONFIG_PATH if config_path is None else config_path
    env_file = ENV_FILE if env_file is None else env_file

    # Level 1: the process environment wins over .env for the same name.
    env: dict[str, str] = {**_read_env_file(env_file), **dict(environ)}

    def env_value(name: str) -> str | None:
        """The variable's value, or None when unset or blank."""
        value = env.get(name)
        return value.strip() if value is not None and value.strip() else None

    # Levels 2 and 3: config.yaml over code defaults.
    cfg = _deep_merge(DEFAULTS, _read_yaml(config_path))
    conf = _Values(cfg)

    # --- llm
    model = conf.text("llm.model", env_value("MODEL_NAME"))
    temperature = conf.number("llm.temperature", float, low=0, high=2)
    timeout = conf.number("llm.timeout_seconds", float, low=0, low_inclusive=False)
    max_retries = conf.number("llm.max_retries", int, low=0)
    fallback_model = conf.text("llm.fallback_model", env_value("FALLBACK_MODEL_NAME"))
    live_agents = _live_agents(conf.get("llm.live_agents"))
    fallback_retries = conf.number("llm.primary_max_retries_with_fallback", int, low=0)

    # --- router
    router_mode = conf.get("router.mode")
    if router_mode not in ROUTER_MODES:
        raise ConfigError(f"router.mode must be one of {', '.join(ROUTER_MODES)}, got {router_mode!r}")
    max_agents = conf.number("router.max_agents", int, low=1)
    min_confidence = conf.number("router.min_confidence", float, low=0, high=1)
    max_query_chars = conf.number("router.max_query_chars", int, low=1)

    max_per_minute = conf.number("router.max_messages_per_minute", int, low=1)

    # --- evaluation
    evaluation_enabled = conf.flag("evaluation.enabled")
    evaluation_timeout = conf.number("evaluation.timeout_seconds", float, low=0, low_inclusive=False)

    # --- moderation
    moderation_enabled = conf.flag("moderation.enabled")
    moderation_timeout = conf.number("moderation.timeout_seconds", float, low=0, low_inclusive=False)

    # --- goals
    goals_max_return = conf.number("goals.max_return", float, low=0, high=1, low_inclusive=False)
    goals_max_years = conf.number("goals.max_years", int, low=1)
    goals_short_years = conf.number("goals.short_timeline_years", float, low=0)
    emergency_months = conf.number("goals.emergency_fund_months", int, low=1, high=24)
    retirement_multiple = conf.number("goals.retirement_multiple", int, low=10, high=50)
    home_down = conf.number("goals.home_down_payment", float, low=0, high=1, low_inclusive=False)
    home_closing = conf.number("goals.home_closing_costs", float, low=0, high=0.2)
    emergency_up_to = conf.number("goals.emergency_monthly_up_to", float, low=0)
    retirement_up_to = conf.number("goals.retirement_monthly_up_to", float, low=0)
    home_price_from = conf.number("goals.home_price_from", float, low=0)
    default_returns = _default_returns(conf, goals_max_return)

    # --- rag
    chunk_size = conf.number("rag.chunk_size", int, low=1)
    chunk_overlap = conf.number("rag.chunk_overlap", int, low=0)
    if chunk_overlap >= chunk_size:
        raise ConfigError(f"rag.chunk_overlap ({chunk_overlap}) must be smaller than rag.chunk_size ({chunk_size})")
    top_k = conf.number("rag.top_k", int, low=1)
    min_score = conf.number("rag.min_score", float, low=0, high=1)
    index_dir = conf.text("rag.index_dir", what="a folder path")
    embed_batch_size = conf.number("rag.embed_batch_size", int, low=1, high=1024)
    query_rewrite, hybrid = conf.flag("rag.query_rewrite"), conf.flag("rag.hybrid")
    rag_history_turns = conf.number("rag.history_turns", int, low=1, high=20)
    rag_candidate_pool = conf.number("rag.candidate_pool", int, low=top_k, high=1000)
    rag_mmr_lambda = conf.number("rag.mmr_lambda", float, low=0, high=1)
    rag_max_per_article = conf.number("rag.max_per_article", int, low=0)
    rag_context_window = conf.number("rag.context_window", int, low=0, high=5)
    rag_rrf_k = conf.number("rag.rrf_k", int, low=1, high=1000)
    embedding_backend = conf.get("rag.embedding_backend")
    if embedding_backend not in EMBEDDING_BACKENDS:
        raise ConfigError(f"rag.embedding_backend must be one of {', '.join(EMBEDDING_BACKENDS)}, got {embedding_backend!r}")
    rag_onnx_threads = conf.number("rag.onnx_threads", int, low=0, high=256)
    embedding_model = conf.text("embedding_model")
    categories = conf.get("knowledge_base.categories")
    if not isinstance(categories, list) or not categories or not all(isinstance(c, str) and c for c in categories):
        raise ConfigError(f"knowledge_base.categories must be a non-empty list of names, got {categories!r}")

    # --- run mode: saved and offline both use the offline market and news data
    run_mode = (env_value("RUN_MODE") or str(cfg.get("run_mode", ""))).strip().lower()
    if run_mode not in RUN_MODES:
        source = "RUN_MODE" if env_value("RUN_MODE") else "run_mode"
        raise ConfigError(f"{source} must be one of {', '.join(RUN_MODES)}, got {run_mode!r}")

    # --- data mode
    data_mode = (env_value("DATA_MODE") or str(conf.get("data.mode"))).strip().lower()
    if data_mode not in DATA_MODES:
        source = "DATA_MODE" if env_value("DATA_MODE") else "data.mode"
        raise ConfigError(f"{source} must be one of {', '.join(DATA_MODES)}, got {data_mode!r}")

    # --- per-source switches: DATA_MODE=mock in the environment beats everything
    force_mock = run_mode != "live" or (env_value("DATA_MODE") or "").lower() == "mock"
    if run_mode != "live":
        data_mode = "mock"
    data_sources = _data_sources(conf.get("data.sources"), data_mode, force_mock)

    # --- market data client
    market_timeout = conf.number("market.timeout_seconds", float, low=0, low_inclusive=False)
    av_per_minute = conf.number("market.alpha_vantage_per_minute", int, low=0)
    av_per_day = conf.number("market.alpha_vantage_per_day", int, low=0)
    max_tickers = conf.number("market.max_tickers", int, low=1)

    # --- news client
    news_timeout = conf.number("news.timeout_seconds", float, low=0, low_inclusive=False)
    news_max_results = conf.number("news.max_results", int, low=1, high=20)
    news_days = conf.number("news.days", int, low=1, high=365)
    news_ticker_days = conf.number("news.ticker_days", int, low=1, high=365)

    # --- cache: CACHE_DURATION_MINUTES overrides both TTLs
    override = env_value("CACHE_DURATION_MINUTES")
    if override is not None:
        ttl = _number("CACHE_DURATION_MINUTES", override, int, low=1)
        market_ttl = news_ttl = ttl
    else:
        market_ttl = conf.number("cache.market_data_ttl_minutes", int, low=1)
        news_ttl = conf.number("cache.news_ttl_minutes", int, low=1)

    max_events = conf.number("cache.max_events", int, low=1, high=100_000)

    # --- Admin view
    admin_refresh = conf.number("admin.refresh_seconds", int, low=1, high=300)
    admin_chart_minutes = conf.number("admin.chart_minutes", int, low=1, high=1440)
    latency_target = conf.number("admin.latency_target_ms", int, low=1, high=600_000)

    # --- portfolio analysis
    sector_pct = conf.number("portfolio.sector_concentration_pct", float, low=0, high=100, low_inclusive=False)
    max_upload_kb = conf.number("portfolio.max_upload_kb", int, low=1, high=10_240)
    max_rows = conf.number("portfolio.max_rows", int, low=1, high=5000)
    update_max_tickers = conf.number("portfolio.update_max_tickers", int, low=1, high=25)

    # --- user profile
    max_name_chars = conf.number("profile.max_name_chars", int, low=1, high=100)
    max_goals = conf.number("profile.max_goals", int, low=1, high=20)

    # --- logging
    log_level = (env_value("LOG_LEVEL") or str(cfg.get("log_level", "INFO"))).upper()
    if log_level not in LOG_LEVELS:
        raise ConfigError(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}, got {log_level!r}")
    log_file_enabled = conf.flag("log_file.enabled")
    log_file_path = conf.text("log_file.path")
    log_file_max_kb = conf.number("log_file.max_kb", int, low=16, high=102_400)
    log_file_backups = conf.number("log_file.backups", int, low=1, high=20)

    # --- observability: tracing is on only when LANGSMITH_API_KEY is set
    project = conf.text("observability.langsmith_project", env_value("LANGSMITH_PROJECT"))
    sample_rate = conf.number("observability.sample_rate", float, low=0, high=1)
    trace_modes = conf.get("observability.run_modes")
    if not isinstance(trace_modes, list) or not all(m in RUN_MODES for m in trace_modes):
        raise ConfigError(f"observability.run_modes must be a list of run modes ({', '.join(RUN_MODES)}), got {trace_modes!r}")
    token_prices = _token_prices(conf.get("observability.prices_per_million_tokens"))

    # --- performance tests
    perf_iterations = conf.number("perf.iterations", int, low=1, high=1000)
    perf_workers = conf.number("perf.workers", int, low=1, high=32)
    perf_search_p95_ms = conf.number("perf.search_p95_ms", float, low=0, low_inclusive=False)
    perf_turn_p95_ms = conf.number("perf.turn_p95_ms", float, low=0, low_inclusive=False)

    # --- config report
    on_startup = conf.flag("config_report.on_startup")
    report_path = conf.text("config_report.path")

    return Settings(
        openai_api_key=env_value("OPENAI_API_KEY") or "",
        alpha_vantage_api_key=env_value("ALPHA_VANTAGE_API_KEY") or "",
        tavily_api_key=env_value("TAVILY_API_KEY") or "",
        google_api_key=env_value("GOOGLE_API_KEY") or "",
        admin_passphrase=env_value("ADMIN_PASSPHRASE") or "",
        langsmith_api_key=env_value("LANGSMITH_API_KEY") or "",
        run_mode=run_mode,
        model=model,
        temperature=temperature,
        timeout_seconds=timeout,
        max_retries=max_retries,
        fallback_model=fallback_model,
        primary_max_retries_with_fallback=fallback_retries,
        live_agents=live_agents,
        router_mode=router_mode,
        max_agents=max_agents,
        min_confidence=min_confidence,
        max_query_chars=max_query_chars,
        max_messages_per_minute=max_per_minute,
        evaluation_enabled=evaluation_enabled,
        evaluation_timeout_seconds=evaluation_timeout,
        moderation_enabled=moderation_enabled,
        moderation_timeout_seconds=moderation_timeout,
        default_return_by_risk=MappingProxyType(default_returns),
        goals_max_return=goals_max_return,
        goals_max_years=goals_max_years,
        goals_short_timeline_years=goals_short_years,
        goals_emergency_fund_months=emergency_months,
        goals_retirement_multiple=retirement_multiple,
        goals_home_down_payment=home_down,
        goals_home_closing_costs=home_closing,
        goals_emergency_monthly_up_to=emergency_up_to,
        goals_retirement_monthly_up_to=retirement_up_to,
        goals_home_price_from=home_price_from,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        min_score=min_score,
        embedding_model=embedding_model,
        index_dir=index_dir,
        embed_batch_size=embed_batch_size,
        rag_query_rewrite=query_rewrite,
        rag_history_turns=rag_history_turns,
        rag_candidate_pool=rag_candidate_pool,
        rag_mmr_lambda=rag_mmr_lambda,
        rag_max_per_article=rag_max_per_article,
        rag_context_window=rag_context_window,
        rag_hybrid=hybrid,
        rag_rrf_k=rag_rrf_k,
        embedding_backend=embedding_backend,
        rag_onnx_threads=rag_onnx_threads,
        kb_categories=tuple(categories),
        data_mode=data_mode,
        data_sources=MappingProxyType(data_sources),
        market_data_ttl_minutes=market_ttl,
        news_ttl_minutes=news_ttl,
        cache_max_events=max_events,
        market_timeout_seconds=market_timeout,
        alpha_vantage_per_minute=av_per_minute,
        alpha_vantage_per_day=av_per_day,
        market_max_tickers=max_tickers,
        news_timeout_seconds=news_timeout,
        news_max_results=news_max_results,
        news_days=news_days,
        news_ticker_days=news_ticker_days,
        log_level=log_level,
        log_file_enabled=log_file_enabled,
        log_file_path=log_file_path,
        log_file_max_kb=log_file_max_kb,
        log_file_backups=log_file_backups,
        config_report_on_startup=on_startup,
        config_report_path=report_path,
        admin_refresh_seconds=admin_refresh,
        admin_chart_minutes=admin_chart_minutes,
        admin_latency_target_ms=latency_target,
        portfolio_sector_concentration_pct=sector_pct,
        portfolio_max_upload_kb=max_upload_kb,
        portfolio_max_rows=max_rows,
        portfolio_update_max_tickers=update_max_tickers,
        profile_max_name_chars=max_name_chars,
        profile_max_goals=max_goals,
        langsmith_project=project,
        trace_sample_rate=sample_rate,
        trace_run_modes=tuple(dict.fromkeys(trace_modes)),
        token_prices=MappingProxyType(token_prices),
        perf_iterations=perf_iterations,
        perf_workers=perf_workers,
        perf_search_p95_ms=perf_search_p95_ms,
        perf_turn_p95_ms=perf_turn_p95_ms,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The app's settings, loaded once. Tests call ``get_settings.cache_clear()`` between runs."""
    return load_settings()
