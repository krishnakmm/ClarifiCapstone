"""The Admin view's Metrics: runtime figures read back from the JSON-lines log file.

``src/core/logger.py`` writes every log record to ``logs/clarifi.jsonl`` (``log_file.*``), already
scrubbed of keys, prompts and holdings. This module reads the per-turn records (agents, router,
``latency_ms``, tools, tokens, errors) and the warnings and errors, and summarizes them for a window
of time. Unlike the cache dashboard, the figures survive a restart.

The helpers (``read_records``, ``turns_frame``, ``summarize_turns``, ``latency_by_agent``,
``tools_frame``, ``problems_frame``) are plain functions, tested without Streamlit.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.core.config import Settings
from src.core.logger import log_file_paths, log_file_target
from src.web_app.components import AGENT_META, CHART_PALETTE, metric_row, router_label
from src.web_app.components import format_cost as turn_cost_label

PROBLEM_LEVELS = ("WARNING", "ERROR", "CRITICAL")
WINDOWS: dict[str, int | None] = {"Last hour": 1, "Last 24 hours": 24, "Last 7 days": 24 * 7, "All": None}
DEFAULT_WINDOW = "Last 24 hours"
RECENT_TURNS = 50
TURN_COLUMNS = ["time", "agents", "router", "latency_ms", "tools", "input_tokens", "output_tokens",
                "cost_usd", "errors", "request_id"]


# --------------------------------------------------------------------------- reading the log (no Streamlit)


def _local_time(ts: Any) -> datetime | None:
    """A record's UTC ``ts`` as a naive local datetime, like the cache dashboard's times."""
    if not isinstance(ts, str):
        return None
    try:
        parsed = datetime.fromisoformat(ts)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed
    return parsed.astimezone().replace(tzinfo=None)


def read_records(paths: list[Path], extra_events: frozenset[str] = frozenset()) -> tuple[list[dict[str, Any]], int]:
    """The turn records and the warnings and errors in ``paths`` (oldest file first), each with a parsed
    ``_time``, and how many lines couldn't be read (a line still being written, or a damaged one).
    Other records (ordinary INFO events) are skipped to keep memory small, except the events named in
    ``extra_events`` (the Config part's step timings)."""
    records: list[dict[str, Any]] = []
    unreadable = 0
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except FileNotFoundError:   # rotated away between listing and reading
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                unreadable += 1
                continue
            if not isinstance(record, dict):
                unreadable += 1
                continue
            if (record.get("event") != "turn" and record.get("level") not in PROBLEM_LEVELS
                    and record.get("event") not in extra_events):
                continue
            when = _local_time(record.get("ts"))
            if when is None:
                unreadable += 1
                continue
            records.append({**record, "_time": when})
    return records, unreadable


def in_window(records: list[dict[str, Any]], hours: int | None, now: datetime) -> list[dict[str, Any]]:
    if hours is None:
        return records
    start = now - timedelta(hours=hours)
    return [r for r in records if r["_time"] >= start]


def agents_label(agents: Any, router: Any) -> str:
    """Readable name for who answered a turn: "Market Analysis + News Synthesizer", or why nobody did."""
    if not isinstance(agents, list) or not agents:
        return "Rejected by input check" if router == "guard" else "No agent (out of scope)"
    return " + ".join(AGENT_META.get(a, {}).get("label", str(a)) for a in agents)


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _cost(value: Any) -> float | None:
    """A turn's ``cost_usd``, or None when it has none: an older record, or a model with no price."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def turns_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per turn, oldest first: time, agents (label), router, latency_ms, tools (count),
    input_tokens, output_tokens, cost_usd (None when not priced), errors (codes, comma-separated), request_id."""
    rows = []
    for r in records:
        if r.get("event") != "turn":
            continue
        errors = r.get("errors") if isinstance(r.get("errors"), list) else []
        tools = r.get("tools") if isinstance(r.get("tools"), list) else []
        rows.append({"time": r["_time"], "agents": agents_label(r.get("agents"), r.get("router")),
                     "router": router_label(r.get("router")), "latency_ms": _int(r.get("latency_ms")),
                     "tools": len(tools), "input_tokens": _int(r.get("input_tokens")),
                     "output_tokens": _int(r.get("output_tokens")), "cost_usd": _cost(r.get("cost_usd")),
                     "errors": ", ".join(str(e) for e in errors), "request_id": str(r.get("request_id", ""))})
    return pd.DataFrame(rows, columns=TURN_COLUMNS)


def summarize_turns(turns: pd.DataFrame) -> dict[str, Any]:
    """Turn count, median and 95th-percentile latency (ms), turns with an error, tokens, and cost: the total of the
    priced turns (None when none is priced) and how many turns had no price."""
    if turns.empty:
        return {"turns": 0, "median_ms": None, "p95_ms": None, "error_turns": 0, "error_rate": None,
                "input_tokens": 0, "output_tokens": 0, "cost_usd": None, "unpriced_turns": 0}
    priced = turns["cost_usd"].dropna()
    error_turns = int((turns["errors"] != "").sum())
    return {"turns": len(turns), "median_ms": float(turns["latency_ms"].median()),
            "p95_ms": float(turns["latency_ms"].quantile(0.95)), "error_turns": error_turns,
            "error_rate": error_turns / len(turns), "input_tokens": int(turns["input_tokens"].sum()),
            "output_tokens": int(turns["output_tokens"].sum()),
            "cost_usd": float(priced.sum()) if len(priced) else None, "unpriced_turns": len(turns) - len(priced)}


def latency_by_agent(turns: pd.DataFrame) -> pd.DataFrame:
    """Per agent (or agent pair): turns, median_ms, p95_ms; busiest first."""
    if turns.empty:
        return pd.DataFrame(columns=["agents", "turns", "median_ms", "p95_ms"])
    grouped = turns.groupby("agents")["latency_ms"]
    out = pd.DataFrame({"turns": grouped.size(), "median_ms": grouped.median(),
                        "p95_ms": grouped.quantile(0.95)}).reset_index()
    return out.sort_values(["turns", "agents"], ascending=[False, True], ignore_index=True)


def tools_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Per tool: calls, how many succeeded, median latency, and the cache status of each call."""
    stats: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("event") != "turn" or not isinstance(r.get("tools"), list):
            continue
        for tool in r["tools"]:
            if not isinstance(tool, dict):
                continue
            s = stats.setdefault(str(tool.get("name", "?")), {"calls": 0, "ok": 0, "latencies": [],
                                                               "hit": 0, "miss": 0, "fallback": 0})
            s["calls"] += 1
            s["ok"] += 1 if tool.get("ok") else 0
            s["latencies"].append(_int(tool.get("latency_ms")))
            status = tool.get("cache_status")
            if status in ("hit", "miss", "fallback"):
                s[status] += 1
    rows = [{"Tool": name, "Calls": s["calls"], "Succeeded (%)": round(100 * s["ok"] / s["calls"], 1),
             "Median (ms)": float(pd.Series(s["latencies"]).median()), "Cache hits": s["hit"],
             "Cache misses": s["miss"], "Fallbacks": s["fallback"]}
            for name, s in sorted(stats.items(), key=lambda kv: (-kv[1]["calls"], kv[0]))]
    return pd.DataFrame(rows, columns=["Tool", "Calls", "Succeeded (%)", "Median (ms)", "Cache hits",
                                       "Cache misses", "Fallbacks"])


def problems_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Warnings and errors by event: level, count, last seen; most frequent first."""
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    for r in records:
        level = r.get("level")
        if level not in PROBLEM_LEVELS:
            continue
        key = (str(r.get("event", "?")), level)
        s = stats.setdefault(key, {"count": 0, "last": r["_time"]})
        s["count"] += 1
        s["last"] = max(s["last"], r["_time"])
    rows = [{"Event": event, "Level": level, "Count": s["count"], "Last seen": s["last"]}
            for (event, level), s in sorted(stats.items(), key=lambda kv: (-kv[1]["count"], kv[0]))]
    return pd.DataFrame(rows, columns=["Event", "Level", "Count", "Last seen"])


def format_cost(usd: float | None) -> str:
    """Dollars, with enough places for the fractions of a cent one turn costs; a dash when no turn is priced."""
    return "—" if usd is None else turn_cost_label(usd)


def format_ms(ms: float | None) -> str:
    if ms is None:
        return "—"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.2f} s"


# --------------------------------------------------------------------------- the view


def _signature(paths: list[Path]) -> tuple:
    """Changes whenever a log file grows or rotates, so the cached read is redone."""
    sig = []
    for p in paths:
        try:
            st_ = p.stat()
        except FileNotFoundError:
            continue
        sig.append((str(p), st_.st_mtime_ns, st_.st_size))
    return tuple(sig)


@st.cache_data(show_spinner=False, max_entries=4)
def _load(signature: tuple) -> tuple[list[dict[str, Any]], int]:
    return read_records([Path(entry[0]) for entry in signature])


def render_metrics(settings: Settings) -> None:
    target = log_file_target()
    if target is None:
        st.info("The log file is off (`log_file.enabled: false` in config.yaml), so there's nothing to read. "
                "Turn it on and restart the app.", icon=":material/info:")
        return
    paths = log_file_paths()
    signature = _signature(paths)
    size_kb = sum(entry[2] for entry in signature) / 1024
    top = st.columns([3, 1])
    with top[0]:
        window = st.segmented_control("Window", list(WINDOWS), default=DEFAULT_WINDOW, key="admin_metrics_window",
                                      label_visibility="collapsed") or DEFAULT_WINDOW
    with top[1]:
        st.button(":material/refresh: Refresh", key="admin_metrics_refresh", width="stretch")
    st.caption(f"From `{target[0].name}` and {max(len(paths) - 1, 0)} older file(s), {size_kb:,.0f} KB · "
               "chat turns, their tools, and warnings and errors · kept across restarts · tab actions "
               "aren't timed yet.")
    if not signature:
        st.info("No log file yet. Ask a question in the Chat tab and it will appear.", icon=":material/info:")
        return

    records, unreadable = _load(signature)
    now = datetime.now()
    records = in_window(records, WINDOWS[window], now)
    turns = turns_frame(records)
    summary = summarize_turns(turns)
    problems = problems_frame(records)
    goal = settings.admin_latency_target_ms
    metric_row({
        "Turns": summary["turns"],
        "Median latency": format_ms(summary["median_ms"]),
        "95th percentile": {"value": format_ms(summary["p95_ms"]),
                            "help": f"95% of turns finished within this. Target: under {format_ms(goal)} "
                                    "(admin.latency_target_ms)."},
        "Errors": {"value": summary["error_turns"] if summary["turns"] else "—",
                   "help": "Turns where an agent returned an error code; the user still got a friendly answer."},
        "Warnings": {"value": int(problems["Count"].sum()) if not problems.empty else 0,
                     "help": "Logged warnings and errors: fallbacks, failed sources, agent errors (table below)."},
        "Tokens": {"value": f"{summary['input_tokens'] + summary['output_tokens']:,}",
                   "help": f"{summary['input_tokens']:,} in · {summary['output_tokens']:,} out."},
        "Cost": {"value": format_cost(summary["cost_usd"]),
                 "help": f"Estimated at {settings.model}'s price in observability.prices_per_million_tokens."
                         + (f" {summary['unpriced_turns']} turn(s) have no price." if summary["unpriced_turns"] else "")},
    })
    if unreadable:
        st.caption(f"{unreadable} line(s) couldn't be read and were skipped.")
    if turns.empty:
        st.info(f"No chat turns in this window ({window.lower()}).", icon=":material/info:")
    else:
        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(_latency_over_time(turns, goal), width="stretch", key="admin_metrics_latency")
        with right:
            st.plotly_chart(_latency_by_agent_chart(latency_by_agent(turns), goal), width="stretch",
                            key="admin_metrics_by_agent")

    tools = tools_frame(records)
    with st.expander(f"Tools ({len(tools)})", expanded=not tools.empty):
        if tools.empty:
            st.caption("No tool calls in this window.")
        else:
            st.dataframe(tools, hide_index=True, width="stretch")
    with st.expander(f"Warnings and errors ({len(problems)})", expanded=False):
        if problems.empty:
            st.caption("None in this window.")
        else:
            st.dataframe(problems, hide_index=True, width="stretch",
                         column_config={"Last seen": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss")})
    with st.expander(f"Recent turns (latest {min(len(turns), RECENT_TURNS)})", expanded=False):
        recent = turns.iloc[::-1].head(RECENT_TURNS).rename(columns={
            "time": "Time", "agents": "Agents", "router": "Router", "latency_ms": "Latency (ms)",
            "tools": "Tools", "input_tokens": "Tokens in", "output_tokens": "Tokens out", "cost_usd": "Cost (USD)",
            "errors": "Errors",
            "request_id": "Request id"})
        st.dataframe(recent, hide_index=True, width="stretch",
                     column_config={"Time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss")})


def _target_line(fig: go.Figure, goal_ms: int, *, horizontal: bool) -> None:
    # The label takes the theme's text colour, so it reads in light and dark mode; the slate
    # line is at least 3:1 on both backgrounds.
    style = dict(line_dash="dash", line_color="#64748B", line_width=1,
                 annotation_text=f"{goal_ms / 1000:g} s target")
    if horizontal:
        fig.add_hline(y=goal_ms / 1000, annotation_position="top left", **style)
    else:
        fig.add_vline(x=goal_ms / 1000, annotation_position="top right", **style)


def _layout(fig: go.Figure, title: str, **extra: Any) -> None:
    fig.update_layout(title=title, height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=44, b=24, l=24, r=16), legend=dict(orientation="h", y=-0.2), **extra)


def _latency_over_time(turns: pd.DataFrame, goal_ms: int) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=turns["time"], y=turns["latency_ms"] / 1000, mode="markers", name="Turn",
        marker=dict(size=8, color=CHART_PALETTE[0], line=dict(width=1, color="white")),
        customdata=turns[["agents"]], hovertemplate="%{x|%b %d %H:%M:%S}<br>%{customdata[0]}<br>"
                                                    "%{y:.2f} s<extra></extra>"))
    _target_line(fig, goal_ms, horizontal=True)
    _layout(fig, "Latency of each turn", yaxis=dict(title="Seconds", rangemode="tozero"), showlegend=False)
    return fig


def _latency_by_agent_chart(by_agent: pd.DataFrame, goal_ms: int) -> go.Figure:
    fig = go.Figure()
    for column, name, color in (("median_ms", "Median", CHART_PALETTE[0]), ("p95_ms", "95th percentile",
                                                                             CHART_PALETTE[1])):
        fig.add_trace(go.Bar(y=by_agent["agents"], x=by_agent[column] / 1000, name=name, orientation="h",
                             marker_color=color, customdata=by_agent[["turns"]],
                             hovertemplate="%{y}: %{x:.2f} s " + name.lower()
                                           + " (%{customdata[0]} turns)<extra></extra>"))
    _target_line(fig, goal_ms, horizontal=False)
    _layout(fig, "Latency by agent", barmode="group", bargap=0.3, xaxis=dict(title="Seconds", rangemode="tozero"),
            yaxis=dict(autorange="reversed"))
    return fig
