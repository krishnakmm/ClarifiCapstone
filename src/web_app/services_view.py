"""The Admin view's Services part: which services ClariFi runs on, in the order they're tried, as
lanes like ``docs/providers-and-fallbacks.html``, with badges for the **primary** source, **skipped** ones and
the one **last used**, and average times from the log file. Read-only: settings stay in ``config.yaml`` and
``.env``.

The builders (``mode_line``, ``llm_lane``, ``router_lane``, ``safety_lane``, ``data_lanes``, ``kb_lane``,
``log_facts``, ``apply_facts``, ``lanes_html``, ``agent_rows``, ``index_status``) are plain functions, tested
without Streamlit. Keys show only as set or not set, through the config report's own check
(``src/core/config_report.py``); a value is never read here.

Where "last used" comes from: the market and news caches record which source answered last (market data is one
badge, as quotes, history and key figures share a cache); the LLM, the router and the embedding model come from
the log file. The log records each tool call's time and cache status but not which provider answered, so the
average times are per lane (cache hit, live call, fallback), not per box.
"""
from __future__ import annotations

import html
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from typing import Any

import streamlit as st

from src.core import config_report
from src.core.config import Settings
from src.data import market_api, news_api
from src.data.cache import registered_caches
from src.web_app import metrics
from src.web_app.components import AGENT_META

MODE_LINES = {
    "live": ("Live: real API calls.", "success"),
    "saved": ("Saved: offline prices and news; an LLM answer is reused for the same prompt, otherwise one real "
              "call that is then saved.", "warning"),
    "offline": ("Offline: no calls at all. Offline prices and news, no LLM.", "warning"),
}

# (name, data it uses, what it does without the LLM), in the app's order
AGENTS = (
    ("finance_qa", "Knowledge-base search", "Shows the passages it found"),
    ("tax_qa", "Knowledge-base search (tax articles)", "Shows the passages it found"),
    ("portfolio", "Your loaded portfolio · market data · calculators", "Plain-code analysis and figures"),
    ("market", "Market data", "The figures, with a short notice"),
    ("goals", "Calculators", "Simple rules read the goal; a fixed-template plan"),
    ("news", "News search", "Lists the results, with a short notice"),
)

TIMING_HOURS = 24
LOG_EVENTS = frozenset({"step_finished", "step_failed"})   # INFO records the timings need, besides turns
TOOL_LANES = {"get_quote": "quotes", "get_history": "history", "get_fundamentals": "history",
              "search_news": "news", "kb_search": "kb"}
STATUS_LABELS = {"hit": "cache hit", "miss": "live call", "fallback": "fallback", "n/a": "search"}
# a cache's recorded answering source -> the box it marks
OUTCOME_BOXES = {"cache": "cache", "alpha_vantage": "alpha_vantage", "yfinance": "yfinance", "tavily": "tavily",
                 "expired_cache": "expired_cache", "sample_fallback": "offline", "sample_mock": "offline",
                 "unavailable": "unavailable"}
KIND_LABELS = {"api": "External API (key, limits)", "lib": "Library or local", "cache": "Cache",
               "sample": "Committed offline file", "end": "Last resort"}


def mode_line(settings: Settings) -> tuple[str, str]:
    """(text, kind) for the line at the top; kind is a Streamlit alert name."""
    text, kind = MODE_LINES[settings.run_mode]
    return f"{text} Data mode: {settings.data_mode}.", kind


def llm_available(settings: Settings, has_key: Mapping[str, bool]) -> bool:
    return settings.run_mode != "offline" and (has_key.get("OPENAI_API_KEY", False)
                                               or has_key.get("GOOGLE_API_KEY", False))


# --------------------------------------------------------------------------- lanes


def box(key: str, name: str, kind: str, lines: Iterable[str] = (), skipped: str = "") -> dict[str, Any]:
    return {"key": key, "name": name, "kind": kind, "lines": [line for line in lines if line],
            "skipped": skipped, "primary": False, "last": None}


def lane(key: str, title: str, boxes: list[dict[str, Any]], *, joiner: str = "→", note: str = "",
         primary: bool = True) -> dict[str, Any]:
    """A lane; with ``primary`` the first box that isn't skipped, a cache or a last resort is marked primary."""
    if primary:
        for b in boxes:
            if not b["skipped"] and b["kind"] in ("api", "lib", "sample"):
                b["primary"] = True
                break
    return {"key": key, "title": title, "boxes": boxes, "joiner": joiner, "note": note, "timing": ""}


def llm_lane(settings: Settings, has_key: Mapping[str, bool]) -> dict[str, Any]:
    offline = "offline mode" if settings.run_mode == "offline" else ""
    boxes = []
    if settings.run_mode == "saved":
        boxes.append(box("saved", "Saved answer", "cache", ["same prompt, model and temperature"]))
    boxes += [
        box("openai", "OpenAI", "api", [settings.model, f"temperature {settings.temperature} · "
                                        f"{settings.timeout_seconds:g} s · {settings.max_retries} retries"],
            offline or ("" if has_key.get("OPENAI_API_KEY") else "no key")),
        box("gemini", "Google Gemini", "api", [settings.fallback_model, "never with your own portfolio"],
            offline or ("" if has_key.get("GOOGLE_API_KEY") else "no key")),
        box("plain", "Plain-code answer", "end", ["each agent's answer without the LLM"]),
    ]
    allowed = settings.live_agents
    note = ("Agents allowed to call it: " + ("all 6" if len(allowed) == len(AGENTS)
                                             else ", ".join(AGENT_META[a]["label"] for a in allowed) or "none"))
    return lane("llm", "Language model", boxes, note=note)


def router_lane(settings: Settings, has_key: Mapping[str, bool]) -> dict[str, Any]:
    skipped = ("router.mode: keyword" if settings.router_mode == "keyword"
               else "" if llm_available(settings, has_key) else "no LLM")
    return lane("router", "Router (which agent answers)", [
        box("classifier", "LLM classifier", "api", [f"confidence ≥ {settings.min_confidence:g}",
                                                    f"up to {settings.max_agents} agents"], skipped),
        box("keyword", "Keyword match", "lib", ["plain code"]),
    ])


def safety_lane(settings: Settings, has_key: Mapping[str, bool]) -> dict[str, Any]:
    if not settings.moderation_enabled:
        skipped = "turned off"
    elif settings.run_mode == "offline":
        skipped = "offline mode"
    else:
        skipped = "" if has_key.get("OPENAI_API_KEY") else "no OpenAI key"
    answer = "" if settings.evaluation_enabled and llm_available(settings, has_key) else "off or no LLM"
    return lane("safety", "Safety checks (each runs on its own)", [
        box("moderation", "OpenAI moderation", "api", ["free · typed messages"], skipped),
        box("self_harm", "Self-harm check", "lib", ["plain code · always on"]),
        box("answer_check", "Answer check", "api", [f"{settings.evaluation_timeout_seconds:g} s limit"], answer),
    ], joiner="+", primary=False)


def data_lanes(settings: Settings, has_key: Mapping[str, bool]) -> list[dict[str, Any]]:
    """Quotes, history and key figures, news. Without a key its step is skipped; in mock mode (saved and offline
    runs force it) everything but the offline files is skipped, as the clients don't touch the cache then."""
    av = "" if has_key.get("ALPHA_VANTAGE_API_KEY") else "no key"
    tavily = "" if has_key.get("TAVILY_API_KEY") else "no key"
    ttl_market, ttl_news = f"kept {settings.market_data_ttl_minutes} min", f"kept {settings.news_ttl_minutes} min"
    specs = [
        ("quotes", "Quotes", "market", [
            ("cache", "Cache (fresh)", "cache", [ttl_market], ""), ("alpha_vantage", "Alpha Vantage", "api",
                                                                     [f"{settings.alpha_vantage_per_day} calls a day"], av),
            ("yfinance", "yfinance", "lib", ["no key"], ""), ("expired_cache", "Expired cache", "cache", ["labelled"], ""),
            ("offline", "quotes.json", "sample", ["real closes, labelled"], "")]),
        ("history", "History and key figures", "market", [
            ("cache", "Cache (fresh)", "cache", [ttl_market], ""), ("yfinance", "yfinance", "lib", ["no key"], ""),
            ("alpha_vantage", "Alpha Vantage", "api", ["saved for quotes"], av),
            ("expired_cache", "Expired cache", "cache", ["labelled"], ""),
            ("offline", "history.json · fundamentals.json", "sample", ["labelled"], "")]),
        ("news", "News", "news", [
            ("cache", "Cache (fresh)", "cache", [ttl_news], ""), ("tavily", "Tavily", "api", ["news search"], tavily),
            ("expired_cache", "Expired cache", "cache", ["labelled"], ""),
            ("offline", "news_snapshot.json, then news.json", "sample", ["real headlines, then sample pages"], "")]),
    ]
    lanes = []
    for key, title, source, steps in specs:
        mock = settings.source_mode(source) == "mock"
        reason = (f"{settings.run_mode} mode" if settings.run_mode != "live" else "data mode: mock") if mock else ""
        boxes = [box(k, name, kind, lines, reason if mock and k != "offline" else why)
                 for k, name, kind, lines, why in steps]
        boxes.append(box("unavailable", "Says it's unavailable", "end", ["never invented"]))
        note = f"Offline files only ({reason})." if mock else ""
        lanes.append({**lane(key, title, boxes, note=note), "source": source})
    return lanes


def kb_lane(settings: Settings) -> dict[str, Any]:
    return lane("kb", "Knowledge-base search model", [
        box("model", "Embedding model", "lib", [settings.embedding_model, "runs locally, no API"]),
        box("cached_copy", "Its cached copy", "lib", ["if Hugging Face can't be reached"]),
        box("unavailable", "Says search is unavailable", "end", ["the app keeps working"]),
    ])


def mark_last(lane_: dict[str, Any], key: str, when: datetime | None, label: str = "Last used") -> bool:
    """Put the last-used badge on the lane's box ``key``; False if the lane has no such box."""
    for b in lane_["boxes"]:
        if b["key"] == key:
            b["last"] = f"{label} {when.strftime('%H:%M:%S')}" if when else label
            return True
    return False


# --------------------------------------------------------------------------- from the log file


def _within(times: list[datetime], start: datetime, end: datetime) -> bool:
    return any(start - timedelta(seconds=1) <= t <= end for t in times)


def _avg(values: list[float]) -> str:
    return metrics.format_ms(sum(values) / len(values)) + f" ({len(values)})"


def log_facts(records: list[dict[str, Any]], now: datetime, hours: int = TIMING_HOURS) -> dict[str, Any]:
    """What the log says about the LLM, router and embedding model last used, and average times over the last
    ``hours``. ``records`` come from :func:`metrics.read_records` with :data:`LOG_EVENTS`."""
    turns = [r for r in records if r.get("event") == "turn"]
    events = {name: [r["_time"] for r in records if r.get("event") == name]
              for name in ("llm_fallback", "embedder_cache_fallback")}
    facts: dict[str, Any] = {"llm": None, "router": None, "model": None, "timings": {}, "agent_avg": {}}

    llm_turns = [t for t in turns if metrics._int(t.get("input_tokens")) or metrics._int(t.get("output_tokens"))]
    if llm_turns:
        t = llm_turns[-1]
        start = t["_time"] - timedelta(milliseconds=metrics._int(t.get("latency_ms")))
        facts["llm"] = ("gemini" if _within(events["llm_fallback"], start, t["_time"]) else "openai", t["_time"])
    routed = [t for t in turns if t.get("router") in ("llm", "keyword")]
    if routed:
        facts["router"] = ("classifier" if routed[-1]["router"] == "llm" else "keyword", routed[-1]["_time"])
    loads = [r for r in records if r.get("step") == "embedder.load_model" and r.get("event") in LOG_EVENTS]
    if loads:
        last = loads[-1]
        start = last["_time"] - timedelta(milliseconds=float(last.get("duration_ms") or 0))
        cached = _within(events["embedder_cache_fallback"], start, last["_time"])
        key = "unavailable" if last["event"] == "step_failed" else "cached_copy" if cached else "model"
        facts["model"] = (key, last["_time"])

    since = now - timedelta(hours=hours)
    recent = [r for r in records if r["_time"] >= since]
    timings: dict[str, dict[str, list[float]]] = {}
    for t in (r for r in recent if r.get("event") == "turn"):
        for tool in t.get("tools") or []:
            if isinstance(tool, dict) and tool.get("name") in TOOL_LANES:
                status = STATUS_LABELS.get(str(tool.get("cache_status")), "call")
                timings.setdefault(TOOL_LANES[tool["name"]], {}).setdefault(status, []).append(
                    metrics._int(tool.get("latency_ms")))
        if metrics._int(t.get("input_tokens")) or metrics._int(t.get("output_tokens")):
            timings.setdefault("llm", {}).setdefault("whole turn", []).append(metrics._int(t.get("latency_ms")))
        agents = t.get("agents")
        if isinstance(agents, list) and len(agents) == 1:
            facts["agent_avg"].setdefault(agents[0], []).append(metrics._int(t.get("latency_ms")))
    for r in (r for r in recent if r.get("event") == "step_finished"):
        step = str(r.get("step", ""))
        name = "LLM answer" if step.endswith(".llm_answer") else "model load" if step == "embedder.load_model" else ""
        if name:
            timings.setdefault("llm" if name == "LLM answer" else "kb", {}).setdefault(name, []).append(
                float(r.get("duration_ms") or 0))
    facts["timings"] = {k: " · ".join(f"{status} {_avg(v)}" for status, v in parts.items())
                        for k, parts in timings.items()}
    facts["agent_avg"] = {a: _avg(v) for a, v in facts["agent_avg"].items()}
    return facts


def apply_facts(lanes: list[dict[str, Any]], facts: Mapping[str, Any], cache_stats: Mapping[str, Mapping],
                av_left: int | None = None, av_per_day: int = 25) -> None:
    """Add the last-used badges, the average times and the Alpha Vantage count to ``lanes``, in place."""
    by_key = {l_["key"]: l_ for l_ in lanes}
    for lane_key, fact in (("llm", facts.get("llm")), ("router", facts.get("router")), ("kb", facts.get("model"))):
        if fact and lane_key in by_key:
            mark_last(by_key[lane_key], fact[0], fact[1])
    for l_ in lanes:
        timing = facts.get("timings", {}).get(l_["key"])
        if timing:
            l_["timing"] = f"Avg, last {TIMING_HOURS} h (calls): {timing}"
        source = l_.get("source")
        if not source:
            continue
        stats = cache_stats.get(market_api.CACHE_NAME if source == "market" else news_api.CACHE_NAME) or {}
        last = stats.get("last_outcome")
        if last and OUTCOME_BOXES.get(last["source"]):
            label = "Last used (market data)" if source == "market" else "Last used"
            mark_last(l_, OUTCOME_BOXES[last["source"]], datetime.fromtimestamp(last["at"]), label)
        if l_["key"] == "quotes" and av_left is not None:
            for b in l_["boxes"]:
                if b["key"] == "alpha_vantage":
                    b["lines"].append(f"{av_left} of {av_per_day} left today")


def last_answered(stats: Mapping[str, Any] | None, labels: Mapping[str, str]) -> str:
    """The counts so far by answering source, from one cache's snapshot."""
    if not stats or not stats.get("outcomes"):
        return "Not used yet since the app started."
    return "So far: " + " · ".join(f"{labels.get(s, s)} {n}" for s, n in
                                   sorted(stats["outcomes"].items(), key=lambda item: -item[1])) + "."


# --------------------------------------------------------------------------- HTML

LANE_CSS = """<style>
.cf-legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:.78rem;margin:2px 0 10px;opacity:.85}
.cf-legend span{display:inline-flex;align-items:center;gap:5px}
.cf-sw{display:inline-block;width:14px;height:10px;border-radius:3px;border:1.6px solid}
.cf-lane{border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:9px 11px;margin:0 0 9px}
.cf-head{display:flex;justify-content:space-between;align-items:baseline;gap:4px 12px;flex-wrap:wrap;margin-bottom:6px}
.cf-title{font-weight:700}
.cf-time{font-size:.76rem;opacity:.8}
.cf-steps{display:flex;flex-wrap:wrap;align-items:stretch;gap:6px}
.cf-box{border:1.6px solid;border-radius:8px;padding:5px 9px;min-width:118px;max-width:230px;font-size:.78rem;line-height:1.35}
.cf-name{display:block;font-weight:700;font-size:.84rem}
.cf-api{border-color:#d97706;background:rgba(217,119,6,.10)}
.cf-lib{border-color:#0d9488;background:rgba(13,148,136,.10)}
.cf-cache{border-color:#2563eb;background:rgba(37,99,235,.10)}
.cf-sample{border-color:#7c3aed;border-style:dashed;background:rgba(124,58,237,.10)}
.cf-end{border-color:#e11d48;border-style:dotted;background:rgba(225,29,72,.08)}
.cf-skipped{opacity:.5}
.cf-skipped .cf-name{text-decoration:line-through}
.cf-join{align-self:center;opacity:.65;font-weight:700}
.cf-badge{display:inline-block;border-radius:999px;padding:0 7px;font-size:.68rem;font-weight:700;margin:3px 3px 0 0;white-space:nowrap}
.cf-primary{background:#0f766e;color:#fff}
.cf-last{background:#b45309;color:#fff}
.cf-skip{background:rgba(128,128,128,.28)}
.cf-note{font-size:.74rem;opacity:.8;margin-top:5px}
</style>"""


def _box_html(b: Mapping[str, Any]) -> str:
    e = html.escape
    badges = ""
    if b["primary"]:
        badges += '<span class="cf-badge cf-primary">★ Primary</span>'
    if b["last"]:
        badges += f'<span class="cf-badge cf-last">● {e(b["last"])}</span>'
    if b["skipped"]:
        badges += f'<span class="cf-badge cf-skip">Skipped: {e(b["skipped"])}</span>'
    lines = "".join(f"<br>{e(line)}" for line in b["lines"])
    cls = f"cf-box cf-{b['kind']}" + (" cf-skipped" if b["skipped"] else "")
    return f'<div class="{cls}"><span class="cf-name">{e(b["name"])}</span>{lines.removeprefix("<br>")}{"<br>" + badges if badges else ""}</div>'


def lanes_html(lanes: list[Mapping[str, Any]]) -> str:
    """The lanes as one HTML block (styles included); every text is escaped."""
    e = html.escape
    legend = "".join(f'<span><span class="cf-sw cf-{k}"></span>{e(v)}</span>' for k, v in KIND_LABELS.items())
    out = [LANE_CSS, f'<div class="cf-legend">{legend}</div>']
    for l_ in lanes:
        join = f'<span class="cf-join">{e(l_["joiner"])}</span>'
        steps = join.join(_box_html(b) for b in l_["boxes"])
        timing = f'<span class="cf-time">{e(l_["timing"])}</span>' if l_["timing"] else ""
        note = f'<div class="cf-note">{e(l_["note"])}</div>' if l_["note"] else ""
        out.append(f'<div class="cf-lane"><div class="cf-head"><span class="cf-title">{e(l_["title"])}</span>'
                   f'{timing}</div><div class="cf-steps">{steps}</div>{note}</div>')
    return "".join(out)


# --------------------------------------------------------------------------- tables


def agent_rows(settings: Settings, has_key: Mapping[str, bool],
               agent_avg: Mapping[str, str] | None = None) -> list[dict[str, str]]:
    """One row per agent: its data, whether it may call the LLM, what it does without one, its average turn."""
    llm = llm_available(settings, has_key)
    rows = []
    for name, data, without in AGENTS:
        allowed = name in settings.live_agents
        rows.append({"Agent": AGENT_META[name]["label"], "Data it uses": data,
                     "LLM": "✅" if allowed and llm else ("⛔ off (llm.live_agents)" if not allowed else "⛔ none available"),
                     "Without the LLM": without,
                     f"Avg turn, last {TIMING_HOURS} h": (agent_avg or {}).get(name, "—")})
    return rows


def index_status(settings: Settings, manifest: Mapping[str, Any] | None, problem: str = "") -> dict[str, Any]:
    """The knowledge-base index as the Config part shows it, with a warning when it can't serve searches."""
    if manifest is None:
        return {"built": False, "text": f"Not built ({problem or 'no index'}). Build it with "
                                        "`python -m src.rag.ingest`.",
                "warning": "The knowledge-base index isn't built, so Finance Q&A and Tax Education can't search."}
    built_with = manifest.get("embedding_model", "")
    same = built_with == settings.embedding_model
    try:
        built_at = datetime.fromisoformat(str(manifest.get("built_at"))).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        built_at = "unknown time"
    text = (f"Built {built_at} · {manifest.get('articles', '?')} articles · "
            f"{manifest.get('glossary_terms', 0)} glossary terms · "
            + ("built with the same model ✅" if same else f"built with **{built_with}** ⚠"))
    warning = "" if same else (f"The index was built with {built_with}, not {settings.embedding_model}; rebuild it "
                               "with python -m src.rag.ingest.")
    return {"built": True, "text": text, "warning": warning}


# --------------------------------------------------------------------------- the view


def _index_manifest() -> tuple[dict | None, str]:
    from src.rag import retriever   # FAISS and NumPy, only when this part is open

    try:
        return retriever.get_retriever().manifest, ""
    except retriever.RAGError as exc:
        return None, type(exc).__name__


def _cache_stats() -> dict[str, dict]:
    market_api.get_market_client()   # create the shared clients, so both caches exist
    news_api.get_news_client()
    return {c.name: c.stats() for c in registered_caches()}


@st.cache_data(show_spinner=False, max_entries=4)
def _log_records(signature: tuple) -> list[dict[str, Any]]:
    from pathlib import Path

    records, _ = metrics.read_records([Path(entry[0]) for entry in signature], LOG_EVENTS)
    return records


def render_services(settings: Settings, source_labels: Mapping[str, str],
                    open_report: Callable[[], None] | None = None, report_ready: bool = False) -> None:
    """``open_report`` switches the Admin view to the config report; ``report_ready`` says the page exists."""
    report = config_report.build_report(settings, trigger="admin")
    has_key = {name: is_set for name, is_set, _, _ in report.key_rows}
    manifest, problem = _index_manifest()
    index = index_status(settings, manifest, problem)
    stats = _cache_stats()
    facts = log_facts(_log_records(metrics._signature(metrics.log_file_paths())), datetime.now())

    text, kind = mode_line(settings)
    getattr(st, kind)(text, icon=":material/tune:")
    for warning in report.warnings + ([index["warning"]] if index["warning"] else []):
        st.warning(warning, icon=":material/warning:")
    top = st.columns([4, 1.4], vertical_alignment="center")
    top[0].caption("Read-only: settings come from config.yaml and .env; the config report lists every setting and "
                   "where its value came from. Lanes read left to right: the next box is tried only when the one "
                   "before it can't answer.")
    top[1].button("Open the full config report", icon=":material/description:", key="admin_open_config_report",
                  on_click=open_report, disabled=not report_ready or open_report is None, width="stretch",
                  help="Opens it in Docs." if report_ready else
                  "Not written yet: the app writes docs/config-report.html when it starts "
                  "(config_report.on_startup), or run python -m src.core.config_report.")

    lanes = [llm_lane(settings, has_key), router_lane(settings, has_key), safety_lane(settings, has_key),
             *data_lanes(settings, has_key), kb_lane(settings)]
    for l_ in lanes:
        if l_.get("source"):
            counts = last_answered(stats.get(market_api.CACHE_NAME if l_["source"] == "market"
                                             else news_api.CACHE_NAME), source_labels)
            shared = " Quotes, history and key figures share one cache." if l_["source"] == "market" else ""
            l_["note"] = " ".join(p for p in (l_["note"], counts + shared) if p)
    apply_facts(lanes, facts, stats, market_api.alpha_vantage_calls_left(), settings.alpha_vantage_per_day)
    st.html(lanes_html(lanes))
    st.caption("Times are averages from the log file. It records each call's time and whether it was a cache hit, "
               "a live call or a fallback, but not which provider answered, so times are per lane, not per box.")

    st.markdown("##### :material/smart_toy: Agents")
    st.dataframe(agent_rows(settings, has_key, facts["agent_avg"]), hide_index=True, width="stretch")

    st.markdown("##### :material/menu_book: Knowledge base")
    st.markdown(f"**Index:** {index['text']}")
    st.markdown(f"**Search:** {settings.top_k} results · minimum score {settings.min_score:g} · "
                f"{settings.chunk_size}-character chunks · hybrid keyword search "
                f"{'on' if settings.rag_hybrid else 'off'}")

    set_count = sum(1 for _, is_set, _, _ in report.key_rows if is_set)
    with st.expander(f"API keys ({set_count} of {len(report.key_rows)} set)"):
        st.caption("Set or not set only: values are never read here.")
        st.dataframe([{"Variable": name,
                       "Set": ("⚠ set, unused" if name in config_report.UNUSED_KEYS else "✅ set") if is_set else "❌ not set",
                       "Used for": purpose}
                      for name, is_set, _, purpose in report.key_rows], hide_index=True, width="stretch")

    st.caption("The MCP server's tools, setup and use: the MCP part.")
