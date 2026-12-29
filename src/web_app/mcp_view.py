"""The Admin view's MCP part: the MCP server's tools, how to connect an AI assistant such as
Claude Desktop, whether it can run, and how it has been used, from the log file.

The server runs in its own process, started by the assistant over stdio, and logs each tool call as
``mcp_tool_called`` (tool, ok, error type, latency) to the same log file. So this part can show the last call,
but not whether an assistant is connected right now. The builders (``tool_rows``, ``desktop_config``,
``usage_rows``, ``recent_errors``) are plain functions, tested without Streamlit.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.core.config import REPO_ROOT, Settings
from src.web_app import metrics

MCP_EVENT = "mcp_tool_called"
RECENT_ERRORS = 10
# Where Claude Desktop keeps claude_desktop_config.json and logs/: the usual Windows install, the Microsoft Store
# install (its own folder under Packages), and macOS. Shown when none of them is found on this computer.
DESKTOP_FOLDERS = (r"%APPDATA%\Claude", r"%LOCALAPPDATA%\Packages\Claude_<id>\LocalCache\Roaming\Claude",
                   "~/Library/Application Support/Claude")
DESKTOP_LOG_NAME = "mcp-server-clarifi.log"
USAGE_COLUMNS = ["Tool", "Calls", "Succeeded (%)", "Avg time", "Last call"]
# A few Claude Desktop prompts to try, each with the tool and what a good answer shows.
CHECK_PROMPTS = (
    ("Use ClariFi to explain expense ratios", "search_knowledge_base",
     "Passages with citations to the curated articles. The first search takes about a second while the search "
     "model loads. The first one ever also downloads the model (about 90 MB), which takes longer."),
    ("Get a ClariFi quote for VTI", "get_quote",
     "A price with its source and freshness. Uses one live quote (Alpha Vantage or yfinance), or saved "
     "figures if both fail."),
    ("Analyze a portfolio of 10 VTI and 5 BND with ClariFi", "analyze_portfolio",
     "The portfolio's diversification, risk profile, fees and sector mix, in plain language."),
)


def tool_rows() -> list[dict[str, str]]:
    """Each tool with the first sentence of its description, from the server's own code, so they can't drift."""
    from src.mcp_server.server import TOOLS   # the server module needs no mcp package to import

    rows = []
    for tool in TOOLS:
        doc = " ".join((tool.__doc__ or "").split())
        first = doc.split(". ")[0].rstrip(".") + "." if doc else ""
        rows.append({"Tool": tool.__name__, "What it does": first})
    return rows


def desktop_config(repo_root: Path = REPO_ROOT) -> str:
    """The ``mcpServers`` entry for Claude Desktop's ``claude_desktop_config.json``, with this machine's paths."""
    python = repo_root / ".venv" / "Scripts" / "python.exe"
    if not python.exists():                                   # macOS / Linux virtual environments
        python = repo_root / ".venv" / "bin" / "python"
    entry = {"mcpServers": {"clarifi": {"command": str(python), "args": ["-m", "src.mcp_server.server"],
                                        "env": {"PYTHONPATH": str(repo_root)}}}}
    return json.dumps(entry, indent=2)


def desktop_folders(home: Path | None = None) -> list[Path]:
    """The folders on this computer where Claude Desktop keeps its config and logs, usual install first."""
    home = home or Path.home()
    candidates = [home / "AppData" / "Roaming" / "Claude",
                  *sorted((home / "AppData" / "Local" / "Packages").glob("Claude_*/LocalCache/Roaming/Claude")),
                  home / "Library" / "Application Support" / "Claude"]
    return [folder for folder in candidates if folder.is_dir()]


def desktop_files_note(folders: list[Path]) -> str:
    """Where to find the config file and the log, for the MCP part."""
    if not folders:
        places = ", ".join(f"`{f}`" for f in DESKTOP_FOLDERS)
        return (f"Claude Desktop keeps `claude_desktop_config.json` and `logs\\{DESKTOP_LOG_NAME}` in its folder: {places} "
                "(a Microsoft Store install uses the second). Edit Config opens the right file either way.")
    folder = folders[0]
    config = folder / "claude_desktop_config.json"
    state = "" if config.is_file() else " (not created yet: Edit Config creates it)"
    return (f"On this computer, Claude Desktop's config is `{config}`{state}. If it doesn't connect, its log is "
            f"`{folder / 'logs' / DESKTOP_LOG_NAME}`.")


def calls(records: list[dict[str, Any]], hours: int | None, now: datetime) -> list[dict[str, Any]]:
    return [r for r in metrics.in_window(records, hours, now) if r.get("event") == MCP_EVENT]


def usage_rows(mcp_calls: list[dict[str, Any]], tool_names: tuple[str, ...]) -> pd.DataFrame:
    """Per tool, in the server's order (unused tools too): calls, share that succeeded, average time, last call."""
    rows = []
    for name in tool_names:
        mine = [r for r in mcp_calls if r.get("tool") == name]
        latencies = [metrics._int(r.get("latency_ms")) for r in mine]
        rows.append({
            "Tool": name, "Calls": len(mine),
            "Succeeded (%)": round(100 * sum(1 for r in mine if r.get("ok")) / len(mine), 1) if mine else None,
            "Avg time": metrics.format_ms(sum(latencies) / len(latencies)) if mine else "—",
            "Last call": max(r["_time"] for r in mine).strftime("%Y-%m-%d %H:%M:%S") if mine else "—",
        })
    return pd.DataFrame(rows, columns=USAGE_COLUMNS)


def recent_errors(mcp_calls: list[dict[str, Any]], limit: int = RECENT_ERRORS) -> pd.DataFrame:
    """The latest failed calls: when, which tool, the error's type (never its message)."""
    failed = sorted((r for r in mcp_calls if not r.get("ok")), key=lambda r: r["_time"], reverse=True)[:limit]
    return pd.DataFrame([{"Time": r["_time"].strftime("%Y-%m-%d %H:%M:%S"), "Tool": str(r.get("tool", "?")),
                          "Error": str(r.get("error") or "unknown")} for r in failed],
                        columns=["Time", "Tool", "Error"])


def mcp_installed() -> bool:
    return importlib.util.find_spec("mcp") is not None


# --------------------------------------------------------------------------- the view


@st.cache_data(show_spinner=False, max_entries=4)
def _log_records(signature: tuple) -> list[dict[str, Any]]:
    records, _ = metrics.read_records([Path(entry[0]) for entry in signature], frozenset({MCP_EVENT}))
    return records


def render_mcp(settings: Settings) -> None:
    from src.mcp_server.server import TOOL_NAMES
    from src.web_app.services_view import _index_manifest

    st.caption("ClariFi's MCP server lets an AI assistant such as Claude Desktop use its knowledge base, quotes and "
               "portfolio analysis directly, skipping the chat router. The assistant starts it over stdio.")
    index_ok = _index_manifest()[0] is not None
    left, right = st.columns(2)
    left.markdown(("✅" if mcp_installed() else "❌") + " **`mcp` package** "
                  + ("installed" if mcp_installed() else "not installed: run `pip install -r requirements.txt`"))
    right.markdown(("✅" if index_ok else "❌") + " **Knowledge-base index** "
                   + ("built" if index_ok else "not built: `search_knowledge_base` can't answer until "
                                               "`python -m src.rag.ingest` is run"))

    st.markdown(f"##### :material/build: Tools ({len(TOOL_NAMES)})")
    st.dataframe(tool_rows(), hide_index=True, width="stretch")

    st.markdown("##### :material/cable: Connect Claude Desktop")
    st.caption("Claude Desktop → Settings → Developer → Edit Config, add this, then quit Claude Desktop fully "
               "(tray icon → Quit) and reopen it. The tools icon should list the six tools.")
    st.code(desktop_config(), language="json")
    st.caption(desktop_files_note(desktop_folders()))
    with st.expander("Check it works", expanded=False):
        st.caption("In a new Claude Desktop chat, try one prompt per tool. Each answer should end with ClariFi's "
                   "educational disclaimer, and the calls then appear below.")
        st.dataframe([{"Prompt": p, "Tool": t, "What to expect": e} for p, t, e in CHECK_PROMPTS],
                     hide_index=True, width="stretch")
        st.caption(f"If the tools don't appear or a call fails, read `{DESKTOP_LOG_NAME}` (above): a missing `mcp` "
                   "package, a wrong path in the entry, or an unbuilt index shows up there.")

    st.markdown("##### :material/monitoring: Use, from the log file")
    target = metrics.log_file_target()
    if target is None:
        st.info("The log file is off (`log_file.enabled: false` in config.yaml), so there's no record of calls.",
                icon=":material/info:")
        return
    window = st.segmented_control("Window", list(metrics.WINDOWS), default=metrics.DEFAULT_WINDOW,
                                  key="admin_mcp_window", label_visibility="collapsed") or metrics.DEFAULT_WINDOW
    records = _log_records(metrics._signature(metrics.log_file_paths()))
    recent = calls(records, metrics.WINDOWS[window], datetime.now())
    if not recent:
        st.caption("No tool calls in this window. Calls appear here once an assistant uses the server; it can't "
                   "show whether one is connected right now.")
    else:
        last = max(r["_time"] for r in recent)
        st.caption(f"{len(recent)} calls · last at {last.strftime('%Y-%m-%d %H:%M:%S')}. "
                   "It can't show whether an assistant is connected right now, only when it last called.")
    st.dataframe(usage_rows(recent, TOOL_NAMES), hide_index=True, width="stretch",
                 column_config={"Succeeded (%)": st.column_config.ProgressColumn(
                     "Succeeded (%)", format="%.0f%%", min_value=0, max_value=100)})
    errors = recent_errors(recent)
    with st.expander(f"Recent errors ({len(errors)})", expanded=False):
        if errors.empty:
            st.caption("None in this window.")
        else:
            st.caption("The error's type only; tool arguments and messages aren't logged.")
            st.dataframe(errors, hide_index=True, width="stretch")
