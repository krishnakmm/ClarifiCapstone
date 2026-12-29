"""Config report: a page explaining ClariFi's effective configuration (docs/configuration.md).

Builds ``docs/config-report.html`` (path from ``config_report.path``) from the same sources the
app uses: process environment → ``.env`` → ``config.yaml`` → code defaults. For every setting it
shows the effective value and where it came from. For each API key it shows only whether it is
set and where; **key values are never read into the report**. It also explains what the app
does with this configuration, detecting from the code which parts are built and which are
still planned.

Run on demand (the ``config-report`` skill)::

    python -m src.core.config_report [--out PATH] [--open]

The app also writes it once per process at startup when ``config_report.on_startup`` is true.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from src.core import config
from src.core.config import Settings, get_settings
from src.core.state import AGENT_NAMES

# Tests set this so the report never lands in the real docs/ folder.
OUTPUT_OVERRIDE: Path | None = None

SOURCE_ENV, SOURCE_DOTENV, SOURCE_YAML, SOURCE_DEFAULT = "environment", ".env", "config.yaml", "default"


@dataclass(frozen=True)
class SettingDoc:
    attr: str                # Settings field
    yaml_path: str           # dotted path in config.yaml
    env_var: str | None      # environment variable that overrides it, if any
    meaning: str             # what it does (kept in step with docs/configuration.md)


SETTING_DOCS: tuple[SettingDoc, ...] = (
    SettingDoc("run_mode", "run_mode", "RUN_MODE", "live: real calls. saved: offline data, and each LLM answer is paid for once, then reused. offline: no calls at all."),
    SettingDoc("model", "llm.model", "MODEL_NAME", "OpenAI chat model used by the router and the agents."),
    SettingDoc("temperature", "llm.temperature", None, "Answer randomness (0 = most predictable)."),
    SettingDoc("timeout_seconds", "llm.timeout_seconds", None, "Seconds before an LLM call is abandoned."),
    SettingDoc("max_retries", "llm.max_retries", None, "OpenAI client retries, with backoff, on rate limits and server errors."),
    SettingDoc("live_agents", "llm.live_agents", None,
               "Agents that may call the LLM: all, or a list. The others answer without it, with a short note."),
    SettingDoc("fallback_model", "llm.fallback_model", "FALLBACK_MODEL_NAME",
               "Gemini model that answers when OpenAI is rate-limited, slow or down, if GOOGLE_API_KEY is set."),
    SettingDoc("primary_max_retries_with_fallback", "llm.primary_max_retries_with_fallback", None,
               "OpenAI's retries before Gemini is tried, when a Gemini key is set."),
    SettingDoc("router_mode", "router.mode", None, "llm: the LLM chooses the agent, with keyword rules as the fallback. keyword: the rules only."),
    SettingDoc("max_agents", "router.max_agents", None, "Most agents used for one question."),
    SettingDoc("min_confidence", "router.min_confidence", None, "A class scoring at least this runs. When none does, the app asks what you meant."),
    SettingDoc("max_query_chars", "router.max_query_chars", None, "Longer questions are politely asked to be shortened."),
    SettingDoc("max_messages_per_minute", "router.max_messages_per_minute", None, "Most messages and button presses a minute in one conversation."),
    SettingDoc("evaluation_enabled", "evaluation.enabled", None, "An LLM checks that each Chat answer covers the question (one more short call)."),
    SettingDoc("evaluation_timeout_seconds", "evaluation.timeout_seconds", None, "Seconds before that check is skipped and the answer is shown."),
    SettingDoc("moderation_enabled", "moderation.enabled", None, "Check typed messages with OpenAI's free moderation service. The built-in self-harm check always runs."),
    SettingDoc("moderation_timeout_seconds", "moderation.timeout_seconds", None, "Seconds before the moderation check is skipped and the message carries on."),
    SettingDoc("default_return_by_risk", "goals.default_return_by_risk", None, "Yearly return assumed by Goal Planning when you don't give one."),
    SettingDoc("goals_max_return", "goals.max_return", None, "Highest yearly return Goal Planning accepts; a higher stated return is rejected."),
    SettingDoc("goals_max_years", "goals.max_years", None, "Longest goal timeline accepted, in years."),
    SettingDoc("goals_short_timeline_years", "goals.short_timeline_years", None, "Goals shorter than this get a caution note."),
    SettingDoc("goals_emergency_fund_months", "goals.emergency_fund_months", None, "Months of essential costs in an estimated emergency fund."),
    SettingDoc("goals_retirement_multiple", "goals.retirement_multiple", None, "Estimated retirement target, as a multiple of yearly spending."),
    SettingDoc("goals_home_down_payment", "goals.home_down_payment", None, "Down payment in an estimated home goal, as a share of the price."),
    SettingDoc("goals_home_closing_costs", "goals.home_closing_costs", None, "Closing costs in an estimated home goal, as a share of the price."),
    SettingDoc("goals_emergency_monthly_up_to", "goals.emergency_monthly_up_to", None, "A plain amount up to this is read as monthly essential costs."),
    SettingDoc("goals_retirement_monthly_up_to", "goals.retirement_monthly_up_to", None, "A plain amount up to this is read as monthly spending in retirement."),
    SettingDoc("goals_home_price_from", "goals.home_price_from", None, "A plain amount from this is read as a home's price."),
    SettingDoc("chunk_size", "rag.chunk_size", None, "Characters per knowledge-base chunk."),
    SettingDoc("chunk_overlap", "rag.chunk_overlap", None, "Characters shared by neighbouring chunks."),
    SettingDoc("top_k", "rag.top_k", None, "Passages retrieved per question."),
    SettingDoc("min_score", "rag.min_score", None, "Passages scoring below this are dropped."),
    SettingDoc("index_dir", "rag.index_dir", None, "Folder of the built knowledge-base index (python -m src.rag.ingest)."),
    SettingDoc("embed_batch_size", "rag.embed_batch_size", None, "Texts per embedding batch while building the index."),
    SettingDoc("rag_query_rewrite", "rag.query_rewrite", None, "Rewrite a follow-up into a standalone question before searching."),
    SettingDoc("rag_history_turns", "rag.history_turns", None, "Earlier exchanges the follow-up rewrite sees."),
    SettingDoc("rag_candidate_pool", "rag.candidate_pool", None, "Passages gathered before variety and fusion pick the top ones."),
    SettingDoc("rag_mmr_lambda", "rag.mmr_lambda", None, "Relevance against variety when picking passages (1 = relevance only)."),
    SettingDoc("rag_max_per_article", "rag.max_per_article", None, "Most passages taken from one article (0 = no cap)."),
    SettingDoc("rag_context_window", "rag.context_window", None, "Neighbouring passages sent to the LLM with each result, each side."),
    SettingDoc("rag_hybrid", "rag.hybrid", None, "Also rank by BM25 keywords and merge the two rankings."),
    SettingDoc("rag_rrf_k", "rag.rrf_k", None, "The k of reciprocal rank fusion, used with rag.hybrid."),
    SettingDoc("embedding_backend", "rag.embedding_backend", None,
               "How the embedding model runs: auto (ONNX when onnxruntime is installed), onnx or sentence-transformers."),
    SettingDoc("rag_onnx_threads", "rag.onnx_threads", None, "Threads per ONNX embedding call; 0 lets onnxruntime pick."),
    SettingDoc("embedding_model", "embedding_model", None, "Local embedding model for the knowledge base (no key)."),
    SettingDoc("kb_categories", "knowledge_base.categories", None, "Knowledge-base categories the router can pick from."),
    SettingDoc("data_mode", "data.mode", "DATA_MODE", "live: market and news use real APIs (cached). mock: committed sample data, no network."),
    SettingDoc("data_sources", "data.sources", "DATA_MODE", "Per-source mode (market, news); overrides data.mode. DATA_MODE=mock forces mock for all."),
    SettingDoc("market_timeout_seconds", "market.timeout_seconds", None, "Seconds before a quote request to Alpha Vantage or yfinance is abandoned."),
    SettingDoc("alpha_vantage_per_minute", "market.alpha_vantage_per_minute", None, "Alpha Vantage calls allowed per minute (local counter)."),
    SettingDoc("alpha_vantage_per_day", "market.alpha_vantage_per_day", None, "Alpha Vantage calls allowed per UTC day (local counter)."),
    SettingDoc("market_max_tickers", "market.max_tickers", None, "Most tickers looked up for one chat answer."),
    SettingDoc("news_timeout_seconds", "news.timeout_seconds", None, "Seconds before a Tavily news search is abandoned."),
    SettingDoc("news_max_results", "news.max_results", None, "News results fetched per search."),
    SettingDoc("news_days", "news.days", None, "Only news published in the last N days."),
    SettingDoc("news_ticker_days", "news.ticker_days", None, "The same, for news about one ticker."),
    SettingDoc("market_data_ttl_minutes", "cache.market_data_ttl_minutes", "CACHE_DURATION_MINUTES", "Minutes a quote stays fresh in the cache."),
    SettingDoc("news_ttl_minutes", "cache.news_ttl_minutes", "CACHE_DURATION_MINUTES", "Minutes a news search stays fresh in the cache."),
    SettingDoc("cache_max_events", "cache.max_events", None, "Recent cache events kept per cache for the Admin view's charts."),
    SettingDoc("log_level", "log_level", "LOG_LEVEL", "Detail of the JSON log lines on stderr."),
    SettingDoc("log_file_enabled", "log_file.enabled", None, "Also write every log line to a rotating file, read by the Admin view's Metrics."),
    SettingDoc("log_file_path", "log_file.path", None, "Where the log file is written (relative to the repo root)."),
    SettingDoc("log_file_max_kb", "log_file.max_kb", None, "Size in KB at which the log file starts again, keeping the old one."),
    SettingDoc("log_file_backups", "log_file.backups", None, "Older log files kept."),
    SettingDoc("config_report_on_startup", "config_report.on_startup", None, "Write this page once each time the app starts."),
    SettingDoc("config_report_path", "config_report.path", None, "Where this page is written (relative to the repo root)."),
    SettingDoc("admin_refresh_seconds", "admin.refresh_seconds", None, "Seconds between refreshes of the Admin view's cache dashboard."),
    SettingDoc("admin_chart_minutes", "admin.chart_minutes", None, "Minutes of history the cache dashboard's charts show."),
    SettingDoc("admin_latency_target_ms", "admin.latency_target_ms", None, "Latency target, in ms, drawn on the Admin view's Metrics charts."),
    SettingDoc("portfolio_sector_concentration_pct", "portfolio.sector_concentration_pct", None, "A sector above this share of a portfolio's equity is flagged."),
    SettingDoc("portfolio_max_upload_kb", "portfolio.max_upload_kb", None, "Largest portfolio file accepted, in KB."),
    SettingDoc("portfolio_max_rows", "portfolio.max_rows", None, "Most holdings accepted in one portfolio file."),
    SettingDoc("portfolio_update_max_tickers", "portfolio.update_max_tickers", None, "Most holdings in one market update, largest first."),
    SettingDoc("profile_max_name_chars", "profile.max_name_chars", None, "Longest name accepted on the Profile tab."),
    SettingDoc("profile_max_goals", "profile.max_goals", None, "Most goals in a profile's goal list."),
    SettingDoc("langsmith_project", "observability.langsmith_project", "LANGSMITH_PROJECT",
               "LangSmith project that traces go to, when LANGSMITH_API_KEY is set."),
    SettingDoc("trace_sample_rate", "observability.sample_rate", None, "Share of graph runs traced in LangSmith (0-1)."),
    SettingDoc("trace_run_modes", "observability.run_modes", None, "Run modes that are traced; the others never are."),
    SettingDoc("token_prices", "observability.prices_per_million_tokens", None,
               "USD per million tokens by model, for the cost per turn in the log and the Admin view."),
    SettingDoc("perf_iterations", "perf.iterations", None, "Performance tests (pytest -m perf): timed calls per measurement."),
    SettingDoc("perf_workers", "perf.workers", None, "Performance tests: parallel workers for the concurrent-turns test."),
    SettingDoc("perf_search_p95_ms", "perf.search_p95_ms", None, "Performance tests: a knowledge-base search's 95th-percentile budget, in ms."),
    SettingDoc("perf_turn_p95_ms", "perf.turn_p95_ms", None, "Performance tests: a Chat turn's 95th-percentile budget without the LLM, in ms."),
)

# (variable, used for). The report only ever records whether each is set, never its value.
API_KEYS: tuple[tuple[str, str], ...] = (
    ("OPENAI_API_KEY", "Main LLM: intent router and all six agents"),
    ("ALPHA_VANTAGE_API_KEY", "Live stock quotes (Market agent, Markets tab, MCP get_quote)"),
    ("TAVILY_API_KEY", "News search (News agent)"),
    ("GOOGLE_API_KEY", "Gemini, the fallback LLM when OpenAI is rate-limited, slow or down"),
    ("SERPAPI_API_KEY", "Not used: Tavily was chosen"),
    ("ADMIN_PASSPHRASE", "Unlocks the hidden Admin view: live cache dashboard and the docs pages"),
    ("LANGSMITH_API_KEY", "LangSmith tracing of each answer's steps, tokens and latency; optional"),
)
UNUSED_KEYS = {"SERPAPI_API_KEY"}

STATUS_LABELS = {"active": "built", "planned": "planned", "partial": "partly built"}


def _doc(attr: str) -> SettingDoc:
    return next(d for d in SETTING_DOCS if d.attr == attr)

# config.yaml entries that are designed but not read by the code yet: path -> plan reference.
PLANNED_YAML: dict[str, str] = {}
# Mappings whose keys are the user's to choose (risk levels, model names), so they aren't checked for spelling.
OPEN_YAML = ("goals.default_return_by_risk", "observability.prices_per_million_tokens")


# --------------------------------------------------------------------------- sources


class _Layers:
    """The configuration layers, read the same way ``config.load_settings`` reads them."""

    def __init__(self, environ: Mapping[str, str], env_file: Path | None, config_path: Path | None):
        self._environ = environ
        self._dotenv = config._read_env_file(env_file)
        self.yaml = config._read_yaml(config_path)

    def var_source(self, name: str) -> str | None:
        """Where a variable's effective non-blank value comes from, or None when unset.

        Mirrors the loader: the process environment wins over ``.env`` even when it is blank.
        """
        if name in self._environ:
            return SOURCE_ENV if self._environ[name].strip() else None
        value = self._dotenv.get(name)
        return SOURCE_DOTENV if value is not None and value.strip() else None

    def env_value(self, name: str) -> str | None:
        """The variable's effective non-blank value (environment first, then .env), or None."""
        if name in self._environ:
            return self._environ[name].strip() or None
        value = self._dotenv.get(name)
        return value.strip() if value is not None and value.strip() else None

    def yaml_value(self, dotted: str) -> Any:
        node: Any = self.yaml
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return None
            node = node[part]
        return node

    def yaml_has(self, dotted: str) -> bool:
        node: Any = self.yaml
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return False
            node = node[part]
        return True

    def setting_source(self, doc: SettingDoc) -> str:
        if doc.env_var and self.var_source(doc.env_var):
            return self.var_source(doc.env_var)  # type: ignore[return-value]
        return SOURCE_YAML if self.yaml_has(doc.yaml_path) else SOURCE_DEFAULT

    def unknown_yaml(self) -> tuple[list[str], list[str]]:
        """(planned-but-not-read paths, unknown paths) present in config.yaml."""
        planned, unknown = [], []

        def walk(node: Mapping, defaults: Mapping, prefix: str) -> None:
            for key, value in node.items():
                path = f"{prefix}{key}"
                if path in PLANNED_YAML:
                    planned.append(path)
                elif key not in defaults:
                    unknown.append(path)
                elif isinstance(value, Mapping) and isinstance(defaults[key], Mapping) \
                        and path not in OPEN_YAML:
                    walk(value, defaults[key], path + ".")

        walk(self.yaml, config.DEFAULTS, "")
        return planned, unknown


def _mode_source(layers: _Layers, source_name: str) -> str:
    """Where one data source's effective mode comes from, mirroring the loader's precedence."""
    run_mode = (layers.env_value("RUN_MODE") or str(layers.yaml_value("run_mode") or "live")).strip().lower()
    if run_mode != "live":
        return f"{layers.setting_source(_doc('run_mode'))}: run_mode {run_mode}"
    if (layers.env_value("DATA_MODE") or "").lower() == "mock":
        return f"{layers.var_source('DATA_MODE')}: DATA_MODE=mock"
    if layers.yaml_value(f"data.sources.{source_name}") is not None:
        return f"{SOURCE_YAML}: data.sources.{source_name}"
    return layers.setting_source(_doc("data_mode"))


# --------------------------------------------------------------------------- what's built


def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _settings_has(attr: str) -> bool:
    return attr in {f.name for f in fields(Settings)}


AGENT_MODULES = (
    ("Finance Q&A", "src.agents.finance_qa"),
    ("Portfolio Analysis", "src.agents.portfolio"),
    ("Market Analysis", "src.agents.market"),
    ("Goal Planning", "src.agents.goals"),
    ("News", "src.agents.news"),
    ("Tax Education", "src.agents.tax"),
)
_STUB_MARKER = re.compile(r"""["']stub["']\s*:\s*True""")


def _agent_is_stub(module: str) -> bool:
    """True while the agent's module still returns a sample answer (it marks ``"stub": True``)."""
    spec = importlib.util.find_spec(module)
    if spec is None or not spec.origin:
        return True
    return bool(_STUB_MARKER.search(Path(spec.origin).read_text(encoding="utf-8")))


def _agents_line() -> str:
    real = [label for label, module in AGENT_MODULES if not _agent_is_stub(module)]
    sample = [label for label, module in AGENT_MODULES if _agent_is_stub(module)]
    parts = [f"real answers from {escape(', '.join(real))}" if real else "no agent gives real answers yet"]
    if sample:
        parts.append(f"sample answers from {escape(', '.join(sample))}")
    return "Agents: " + "; ".join(parts) + "."


def _llm_router_built() -> bool:
    return hasattr(importlib.import_module("src.workflow.router"), "route_query")


def _index_built() -> bool:
    store = config.REPO_ROOT / "src" / "rag" / "vector_store"
    return store.is_dir() and any(p.name != ".gitkeep" for p in store.iterdir())


# --------------------------------------------------------------------------- report model


@dataclass
class Area:
    title: str
    status: str              # "active" | "planned" | "partial"
    lines: list[str]


@dataclass
class Report:
    generated: str
    trigger: str
    settings_rows: list[tuple[str, str, str, str, str]]   # setting, env var, value, source, meaning
    key_rows: list[tuple[str, bool, str, str]]             # variable, set?, source, used for
    areas: list[Area]
    warnings: list[str]


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return " · ".join(f"{k} ({_fmt(v)})" if isinstance(v, Mapping) else f"{k} {v}" for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return ", ".join(str(v) for v in value)
    return str(value)


def _chain(steps: list[str]) -> str:
    return " → ".join(steps)


def build_report(
    settings: Settings | None = None,
    environ: Mapping[str, str] | None = None,
    env_file: Path | None = None,
    config_path: Path | None = None,
    trigger: str = "command",
) -> Report:
    """Collect everything the page shows. Defaults are the app's own sources."""
    settings = settings or get_settings()
    layers = _Layers(
        os.environ if environ is None else environ,
        config.ENV_FILE if env_file is None else env_file,
        config.CONFIG_PATH if config_path is None else config_path,
    )

    settings_rows = [
        (d.yaml_path, d.env_var or "", _fmt(getattr(settings, d.attr)), layers.setting_source(d), d.meaning)
        for d in SETTING_DOCS
    ]
    key_rows = []
    for name, purpose in API_KEYS:
        source = layers.var_source(name)
        key_rows.append((name, source is not None, source or "not set", purpose))
    has_key = {name: is_set for name, is_set, _, _ in key_rows}

    areas: list[Area] = []
    warnings: list[str] = []
    s = settings

    # --- language model
    llm_lines = []
    if has_key["OPENAI_API_KEY"]:
        llm_lines.append(f"OpenAI key is set. Model <b>{escape(s.model)}</b>, temperature {s.temperature}, "
                         f"timeout {s.timeout_seconds:g} s, up to {s.max_retries} retries.")
    else:
        llm_lines.append("No OpenAI key: routing uses keyword rules and agents answer without the LLM.")
    if _llm_router_built():
        llm_lines.append("Routing: the LLM classifies each question; keyword rules take over on any LLM error.")
    else:
        llm_lines.append("Routing today: <b>keyword rules</b>; LLM routing isn't built.")
    llm_lines.append("Safety check: OpenAI's free moderation service plus a built-in self-harm check."
                     if s.moderation_enabled and has_key["OPENAI_API_KEY"] and s.run_mode != "offline"
                     else "Safety check: the built-in self-harm check only.")
    llm_lines.append(_agents_line())
    if _settings_has("google_api_key"):
        llm_lines.append(f"Gemini fallback: on ({s.fallback_model} answers when OpenAI is rate-limited, slow or down; "
                         "never for a turn with your own portfolio loaded)." if has_key["GOOGLE_API_KEY"]
                         else "Gemini fallback: off (no Google key).")
    else:
        llm_lines.append("Gemini fallback: planned"
                         + ("; your Google key is already set." if has_key["GOOGLE_API_KEY"] else "."))
    areas.append(Area("Language model", "active" if _llm_router_built() else "partial", llm_lines))

    # --- market data and news
    for title, source_name, module, key, api, sample in (
        ("Market data", "market", "src.data.market_api", "ALPHA_VANTAGE_API_KEY", "Alpha Vantage", "quotes.json"),
        ("News", "news", "src.data.news_api", "TAVILY_API_KEY", "Tavily", "news.json"),
    ):
        built = _module_exists(module)
        mode = s.source_mode(source_name)
        lines = [f"Mode <b>{escape(mode)}</b> (from {escape(_mode_source(layers, source_name))})."]
        ttl = s.market_data_ttl_minutes if title == "Market data" else s.news_ttl_minutes
        if mode == "mock":
            lines.append(f"Serves committed sample data ({sample}) with no network calls.")
        else:
            api_step = api if has_key[key] else f"{api} (skipped: no key)"
            steps = [f"cache ({ttl} min)", api_step]
            if title == "Market data":
                steps.append("yfinance")
                lines.append(f"Alpha Vantage is held to {s.alpha_vantage_per_minute}/min and "
                             f"{s.alpha_vantage_per_day}/day by a local counter; no retries, the next source answers.")
            steps += ["expired cache", sample]
            lines.append("Sources in order: " + escape(_chain(steps)) + ".")
            if not has_key[key]:
                warnings.append(f"{title}: data mode is live but the {api} key isn't set, so {api} is skipped.")
        if not built:
            lines.append(f"Not built yet; the {title.lower()} shown in the app today is sample data.")
        areas.append(Area(title, "active" if built else "planned", lines))

    # --- knowledge base
    kb_lines = [f"Embedding model {escape(s.embedding_model)} runs locally (no key). "
                f"Top {s.top_k} passages, minimum score {s.min_score}."]
    built = _module_exists("src.rag.retriever")
    if not _index_built():
        kb_lines.append("Index not built yet: run src/rag/ingest.py.")
    if not built:
        kb_lines.append("Retrieval not built yet.")
    areas.append(Area("Knowledge base", "active" if built and _index_built() else "planned", kb_lines))

    # --- development switches
    planned_yaml, unknown_yaml = layers.unknown_yaml()
    if _settings_has("live_agents"):
        live = s.live_agents
        everyone = set(live) == set(AGENT_NAMES)
        areas.append(Area("Development switches", "active", [
            f"Router mode: <b>{escape(s.router_mode)}</b>.",
            f"Per-source data: market <b>{escape(s.source_mode('market'))}</b>, news <b>{escape(s.source_mode('news'))}</b>.",
            "Live agents: " + ("<b>all</b>." if everyone else "<b>none</b>: no LLM calls at all, not even to route a question."
                               if not live else "<b>" + escape(", ".join(live)) + "</b>; the others answer without the LLM."),
        ]))
    else:
        sw = [f"Router mode: active (<b>{escape(s.router_mode)}</b>).",
              f"Per-source data: active (market <b>{escape(s.source_mode('market'))}</b>, "
              f"news <b>{escape(s.source_mode('news'))}</b>).",
              "Live agents is planned."]
        if planned_yaml:
            sw.append("In config.yaml but <b>not read yet</b>: " + escape(", ".join(planned_yaml)) + ".")
        areas.append(Area("Development switches", "partial", sw))
    for path in planned_yaml:
        warnings.append(f"config.yaml has {path}, which isn't read yet ({PLANNED_YAML[path]}).")
    for path in unknown_yaml:
        warnings.append(f"config.yaml has {path}, which the app doesn't recognise. Check the spelling.")

    # --- observability
    if not has_key["LANGSMITH_API_KEY"]:
        trace_line = "LangSmith tracing: off (no LANGSMITH_API_KEY). The app works the same without it."
    elif s.run_mode not in s.trace_run_modes:
        trace_line = (f"LangSmith tracing: key set, but run mode <b>{escape(s.run_mode)}</b> isn't in "
                      "observability.run_modes, so nothing is traced.")
    else:
        trace_line = (f"LangSmith tracing: on, to project <b>{escape(s.langsmith_project)}</b>, "
                      f"{s.trace_sample_rate:.0%} of graph runs, amounts masked; metadata only for a turn with "
                      "your own portfolio loaded.")
    price = s.token_prices.get(s.model)
    cost_line = (f"Cost per turn: priced at {escape(s.model)}'s ${price['input']:g} in and ${price['output']:g} out "
                 "per million tokens." if price else
                 f"Cost per turn: not shown, because {escape(s.model)} has no price in "
                 "observability.prices_per_million_tokens.")
    areas.append(Area("Observability", "active", [trace_line, cost_line]))

    # --- cache, logging, this page
    ttl_source = layers.setting_source(_doc("market_data_ttl_minutes"))
    areas.append(Area("Cache, logging, this page", "active", [
        f"Cache: quotes {s.market_data_ttl_minutes} min, news {s.news_ttl_minutes} min (from {escape(ttl_source)}).",
        f"Logging: {escape(s.log_level)} and above, JSON lines on stderr.",
        f"This page: written on startup = {_fmt(s.config_report_on_startup)}, to {escape(s.config_report_path)}.",
    ]))

    for name in UNUSED_KEYS:
        if has_key[name]:
            warnings.append(f"{name} is set but nothing uses it.")

    return Report(
        generated=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z").strip(),
        trigger=trigger,
        settings_rows=settings_rows,
        key_rows=key_rows,
        areas=areas,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- HTML

_CSS = """
  :root { color-scheme: light dark; --bg:#f7f7f5; --card:#fff; --ink:#1f2430; --muted:#6b7280; --line:#d7d9de;
          --accent:#b45309; --accent-bg:#fef3e2; --ok:#0f766e; --ok-bg:#e6f4f1; --warn:#b91c1c; --warn-bg:#fdecec; }
  @media (prefers-color-scheme: dark) { :root { --bg:#15171c; --card:#1c1f26; --ink:#e8e9ec; --muted:#9aa0ab;
          --line:#343842; --accent:#f0b35a; --accent-bg:#2c2415; --ok:#5eead4; --ok-bg:#14302c; --warn:#fca5a5; --warn-bg:#3a1d1d; } }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); padding:32px 20px 56px;
         font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  .wrap { max-width: 1180px; margin: 0 auto; }
  h1 { font-size:1.5rem; margin:0 0 4px; } h2 { font-size:1.05rem; margin:28px 0 10px; }
  .sub { color:var(--muted); font-size:0.9rem; line-height:1.5; margin:6px 0 0; }
  a { color: var(--accent); }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap:12px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
  .card h3 { margin:0 0 8px; font-size:0.95rem; display:flex; gap:8px; align-items:center; }
  .card p { margin:4px 0; font-size:0.85rem; line-height:1.45; }
  .pill { font-size:0.7rem; font-weight:600; border-radius:999px; padding:1px 9px; border:1px solid; }
  .active { color:var(--ok); background:var(--ok-bg); } .planned { color:var(--muted); }
  .partial { color:var(--accent); background:var(--accent-bg); }
  .yes { color:var(--ok); font-weight:600; } .no { color:var(--muted); }
  table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line);
          border-radius:12px; overflow:hidden; font-size:0.83rem; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
  th { color:var(--muted); font-weight:600; background:var(--bg); }
  code { background:var(--accent-bg); color:var(--accent); border-radius:4px; padding:1px 5px; font-size:0.85em; }
  .src-environment, .src-env { color:var(--accent); font-weight:600; } .src-default { color:var(--muted); }
  .warn { background:var(--warn-bg); color:var(--warn); border-radius:12px; padding:10px 14px; font-size:0.85rem; }
  .warn li { margin:3px 0; }
  footer { margin-top:28px; padding-top:14px; border-top:1px solid var(--line); font-size:0.8rem; color:var(--muted); }
  nav.docnav { display:flex; flex-wrap:wrap; gap:4px 16px; font-size:0.82rem; margin:0 0 14px; padding-bottom:10px;
               border-bottom:1px solid var(--line); }
  nav.docnav a { text-decoration:none; } nav.docnav a:hover { text-decoration:underline; }
  nav.docnav a[aria-current="page"] { color:var(--ink); font-weight:600; }
  /* clarifi-brand:start (ClariFi brand bar, same on every page in docs/; matches the app's header banner) */
  :root { --brand: #0F766E; }
  @media (prefers-color-scheme: dark) { :root { --brand: #5EEAD4; } }
  .docbar { display: flex; align-items: center; flex-wrap: wrap; gap: 10px 28px; padding: 10px 16px; margin: 0 0 20px;
            border-radius: 14px; border: 1px solid rgba(15, 118, 110, 0.28);
            background: linear-gradient(135deg, rgba(15, 118, 110, 0.10), rgba(217, 119, 6, 0.08)); }
  .docbrand { display: flex; align-items: center; gap: 10px; color: inherit; text-decoration: none; }
  .docbrand svg { width: 32px; height: 32px; flex: none; display: block; }
  .docbrand-name { display: block; font-size: 1.1rem; font-weight: 700; letter-spacing: -0.015em; line-height: 1.15; }
  .docbrand-tag { display: block; font-size: 0.76rem; opacity: 0.78; }
  .docbar nav.docnav { margin: 0; padding: 0; border: 0; }
  .docbar nav.docnav a { color: var(--brand); }
  .docbar nav.docnav a[aria-current="page"] { color: inherit; }
  /* clarifi-brand:end */
"""

# The nav bar every page in docs/ carries (keep in step with docs/index.html and the plan viewer).
# Links are relative to docs/, where this page is written by default.
_DOCNAV = """<div class="docbar">
  <!-- clarifi-brand:start -->
  <a class="docbrand" href="index.html" title="ClariFi docs home">
    <svg viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <defs>
        <linearGradient id="docbrandBg" x1="4" y1="4" x2="44" y2="44" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#0F766E"/><stop offset="100%" stop-color="#0D9488"/></linearGradient>
        <linearGradient id="docbrandSpark" x1="14" y1="32" x2="36" y2="14" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#FDE68A"/><stop offset="100%" stop-color="#F59E0B"/></linearGradient>
      </defs>
      <rect x="2" y="2" width="44" height="44" rx="12" fill="url(#docbrandBg)"/>
      <path d="M12 31L20.5 22.5L26 27L35.5 16.5" stroke="url(#docbrandSpark)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M29.5 16.5H35.5V22.5" stroke="url(#docbrandSpark)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="12" cy="31" r="2.2" fill="#FEF3C7"/>
    </svg>
    <span><span class="docbrand-name">ClariFi</span><span class="docbrand-tag">Your AI Financial Literacy Coach · Docs</span></span>
  </a>
  <!-- clarifi-brand:end -->
  <nav class="docnav" aria-label="ClariFi docs">
      <a href="index.html">← Docs home</a>
      <a href="architecture-high-level.html">Architecture</a>
      <a href="providers-and-fallbacks.html">LLMs, Tools &amp; Fallbacks</a>
      <a href="prompts-and-disclaimers.html">Prompts &amp; Disclaimers</a>
      <a href="config-report.html" aria-current="page">Configuration Report</a>
    </nav>
</div>"""


def render_html(report: Report) -> str:
    def src_cls(source: str) -> str:
        return {SOURCE_ENV: "src-environment", SOURCE_DOTENV: "src-env", SOURCE_DEFAULT: "src-default"}.get(source, "")

    areas = "\n".join(
        f'<div class="card"><h3>{escape(a.title)} <span class="pill {a.status}">'
        f'{STATUS_LABELS[a.status]}</span></h3>'
        + "".join(f"<p>{line}</p>" for line in a.lines) + "</div>"
        for a in report.areas
    )
    keys = "\n".join(
        f"<tr><td><code>{escape(n)}</code></td>"
        f'<td class="{"yes" if is_set else "no"}">{"set" if is_set else "not set"}</td>'
        f"<td>{escape(src)}</td><td>{escape(purpose)}</td></tr>"
        for n, is_set, src, purpose in report.key_rows
    )
    rows = "\n".join(
        f"<tr><td><code>{escape(path)}</code></td><td>{escape(env) if env else '—'}</td>"
        f"<td>{escape(value)}</td><td class=\"{src_cls(src)}\">{escape(src)}</td><td>{escape(meaning)}</td></tr>"
        for path, env, value, src, meaning in report.settings_rows
    )
    warnings = (
        '<div class="warn"><b>Check these</b><ul>'
        + "".join(f"<li>{escape(w)}</li>" for w in report.warnings) + "</ul></div>"
        if report.warnings else '<p class="sub">No warnings.</p>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ClariFi — Configuration Report</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg viewBox=%270 0 48 48%27 fill=%27none%27 xmlns=%27http://www.w3.org/2000/svg%27 %3E %3Cdefs%3E %3ClinearGradient id=%27favBg%27 x1=%274%27 y1=%274%27 x2=%2744%27 y2=%2744%27 gradientUnits=%27userSpaceOnUse%27%3E%3Cstop offset=%270%25%27 stop-color=%27%230F766E%27/%3E%3Cstop offset=%27100%25%27 stop-color=%27%230D9488%27/%3E%3C/linearGradient%3E %3ClinearGradient id=%27favSpark%27 x1=%2714%27 y1=%2732%27 x2=%2736%27 y2=%2714%27 gradientUnits=%27userSpaceOnUse%27%3E%3Cstop offset=%270%25%27 stop-color=%27%23FDE68A%27/%3E%3Cstop offset=%27100%25%27 stop-color=%27%23F59E0B%27/%3E%3C/linearGradient%3E %3C/defs%3E %3Crect x=%272%27 y=%272%27 width=%2744%27 height=%2744%27 rx=%2712%27 fill=%27url%28%23favBg%29%27/%3E %3Cpath d=%27M12 31L20.5 22.5L26 27L35.5 16.5%27 stroke=%27url%28%23favSpark%29%27 stroke-width=%273.2%27 stroke-linecap=%27round%27 stroke-linejoin=%27round%27/%3E %3Cpath d=%27M29.5 16.5H35.5V22.5%27 stroke=%27url%28%23favSpark%29%27 stroke-width=%273.2%27 stroke-linecap=%27round%27 stroke-linejoin=%27round%27/%3E %3Ccircle cx=%2712%27 cy=%2731%27 r=%272.2%27 fill=%27%23FEF3C7%27/%3E %3C/svg%3E">
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
  {_DOCNAV}
  <h1>ClariFi — Configuration Report</h1>
  <p class="sub">Generated {escape(report.generated)} by {escape(report.trigger)}, from this machine's environment, <code>.env</code>
  and <code>config.yaml</code>. Precedence: environment → .env → config.yaml → default. API keys show only whether they are set,
  never their values. Restart the app after changing a setting. Explanations: <a href="configuration.md">configuration.md</a>.</p>

  <h2>What ClariFi does with this configuration</h2>
  <div class="grid">
{areas}
  </div>

  <h2>Warnings</h2>
  {warnings}

  <h2>API keys</h2>
  <table><tr><th>Variable</th><th>Status</th><th>From</th><th>Used for</th></tr>
{keys}
  </table>

  <h2>Settings</h2>
  <table><tr><th>config.yaml</th><th>Env override</th><th>Effective value</th><th>From</th><th>Meaning</th></tr>
{rows}
  </table>

  <footer>Local, generated page (gitignored). Regenerate with <code>python -m src.core.config_report --open</code>,
  or by restarting the app.
  Related: <a href="providers-and-fallbacks.html">LLMs, Tools &amp; Fallbacks</a> (what each key unlocks, and its fallback)
  · <a href="configuration.md">configuration.md</a> · <a href="../.env.example">.env.example</a> (the variables you can set).</footer>
</div>
</body>
</html>
"""


# --------------------------------------------------------------------------- write


def output_path(settings: Settings | None = None) -> Path:
    if OUTPUT_OVERRIDE is not None:
        return OUTPUT_OVERRIDE
    path = Path((settings or get_settings()).config_report_path)
    return path if path.is_absolute() else config.REPO_ROOT / path


def write_report(trigger: str = "command", out: Path | None = None) -> tuple[Path, Report]:
    """Build the report and write it. Raises ``OSError`` if the file can't be written."""
    settings = get_settings()
    report = build_report(settings, trigger=trigger)
    path = out or output_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report), encoding="utf-8")
    return path, report


def main(argv: list[str] | None = None, opener: Callable[[str], Any] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the ClariFi configuration report.")
    parser.add_argument("--out", type=Path, help="output file (default: config_report.path)")
    parser.add_argument("--open", action="store_true", help="open the page in a browser")
    args = parser.parse_args(argv)
    path, report = write_report(trigger="command", out=args.out)
    print(f"Wrote {path}")
    print(f"  {len(report.settings_rows)} settings, {sum(r[1] for r in report.key_rows)} of "
          f"{len(report.key_rows)} API keys set, {len(report.warnings)} warnings")
    for w in report.warnings:
        print(f"  warning: {w}")
    if args.open:
        if opener is None:
            import webbrowser
            opener = webbrowser.open
        opener(path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
