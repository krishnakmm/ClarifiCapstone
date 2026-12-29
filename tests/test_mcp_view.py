"""The Admin view's MCP part (src/web_app/mcp_view.py): tools, Claude Desktop setup, use from the log.

The builders are tested on hand-made log records; the view through AppTest in tests/test_admin.py.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

from src.mcp_server.server import TOOL_NAMES
from src.web_app import mcp_view as mv

NOW = datetime(2026, 12, 21, 12, 0, 0)


def call(minutes_ago, tool, ok=True, error=None, latency=100):
    return {"event": "mcp_tool_called", "tool": tool, "ok": ok, "error": error, "latency_ms": latency,
            "_time": NOW - timedelta(minutes=minutes_ago)}


def test_tool_rows_list_every_tool_with_the_first_sentence_of_its_description():
    rows = mv.tool_rows()
    assert [r["Tool"] for r in rows] == list(TOOL_NAMES)
    assert all(r["What it does"].endswith(".") and ". " not in r["What it does"] for r in rows)
    assert next(r for r in rows if r["Tool"] == "get_article")["What it does"] == "One whole knowledge-base article, by id."


def test_desktop_config_uses_this_machines_paths(tmp_path):
    (tmp_path / ".venv" / "Scripts").mkdir(parents=True)
    (tmp_path / ".venv" / "Scripts" / "python.exe").write_text("", encoding="utf-8")
    entry = json.loads(mv.desktop_config(tmp_path))["mcpServers"]["clarifi"]
    assert entry == {"command": str(tmp_path / ".venv" / "Scripts" / "python.exe"),
                     "args": ["-m", "src.mcp_server.server"], "env": {"PYTHONPATH": str(tmp_path)}}


def test_desktop_config_falls_back_to_a_posix_virtual_environment(tmp_path):
    entry = json.loads(mv.desktop_config(tmp_path))["mcpServers"]["clarifi"]
    assert entry["command"] == str(tmp_path / ".venv" / "bin" / "python")


def test_calls_keep_only_mcp_records_in_the_window():
    records = [call(10, "get_quote"), call(60 * 30, "get_quote"), {"event": "turn", "_time": NOW}]
    assert [r["tool"] for r in mv.calls(records, 24, NOW)] == ["get_quote"]
    assert len(mv.calls(records, None, NOW)) == 2


def test_usage_rows_count_calls_success_average_and_last_call_per_tool_in_server_order():
    recent = [call(30, "get_quote", latency=200), call(10, "get_quote", ok=False, error="ToolProblem", latency=400),
              call(5, "list_categories", latency=50)]
    usage = mv.usage_rows(recent, TOOL_NAMES).set_index("Tool")
    assert list(usage.index) == list(TOOL_NAMES)                                  # unused tools listed too
    assert usage.loc["get_quote", "Calls"] == 2 and usage.loc["get_quote", "Succeeded (%)"] == 50.0
    assert usage.loc["get_quote", "Avg time"] == "300 ms"
    assert usage.loc["get_quote", "Last call"] == "2026-12-21 11:50:00"
    assert usage.loc["get_article", "Calls"] == 0 and usage.loc["get_article", "Avg time"] == "—"
    assert usage.loc["get_article", "Last call"] == "—"


def test_recent_errors_newest_first_with_the_type_only_and_a_limit():
    recent = [call(30, "get_article", ok=False, error="ToolProblem"), call(20, "get_quote"),
              call(10, "search_knowledge_base", ok=False, error=None)]
    errors = mv.recent_errors(recent)
    assert list(errors["Tool"]) == ["search_knowledge_base", "get_article"]
    assert list(errors["Error"]) == ["unknown", "ToolProblem"]
    assert len(mv.recent_errors(recent, limit=1)) == 1
    assert mv.recent_errors([]).empty and list(mv.recent_errors([]).columns) == ["Time", "Tool", "Error"]


def test_mcp_installed_reports_the_package():
    assert mv.mcp_installed() is True                                             # in requirements.txt


# --------------------------------------------------------------------------- where Claude Desktop keeps its files


def test_desktop_folders_finds_the_usual_and_the_microsoft_store_install(tmp_path):
    from src.web_app.mcp_view import desktop_folders

    assert desktop_folders(tmp_path) == []
    store = tmp_path / "AppData" / "Local" / "Packages" / "Claude_abc123" / "LocalCache" / "Roaming" / "Claude"
    store.mkdir(parents=True)
    assert desktop_folders(tmp_path) == [store]
    usual = tmp_path / "AppData" / "Roaming" / "Claude"
    usual.mkdir(parents=True)
    assert desktop_folders(tmp_path) == [usual, store]          # the usual install first
    mac = tmp_path / "Library" / "Application Support" / "Claude"
    mac.mkdir(parents=True)
    assert desktop_folders(tmp_path)[-1] == mac


def test_desktop_files_note_names_this_computers_config_and_log(tmp_path):
    from src.web_app.mcp_view import DESKTOP_FOLDERS, desktop_files_note

    note = desktop_files_note([tmp_path])
    assert str(tmp_path / "claude_desktop_config.json") in note and "not created yet" in note
    assert str(tmp_path / "logs" / "mcp-server-clarifi.log") in note
    (tmp_path / "claude_desktop_config.json").write_text("{}", encoding="utf-8")
    assert "not created yet" not in desktop_files_note([tmp_path])
    unknown = desktop_files_note([])                           # not installed, or somewhere else: every usual place
    assert all(folder in unknown for folder in DESKTOP_FOLDERS) and "Microsoft Store" in unknown


def test_check_prompts_try_the_three_tools_step_5_1_names_and_match_the_readme():
    from src.core.config import REPO_ROOT

    assert [tool for _, tool, _ in mv.CHECK_PROMPTS] == ["search_knowledge_base", "get_quote", "analyze_portfolio"]
    assert all(tool in TOOL_NAMES for _, tool, _ in mv.CHECK_PROMPTS)
    readme = (REPO_ROOT / "docs" / "mcp-server.md").read_text(encoding="utf-8")
    for prompt, tool, expect in mv.CHECK_PROMPTS:
        assert f'| "{prompt}" | `{tool}` | {expect} |' in readme
