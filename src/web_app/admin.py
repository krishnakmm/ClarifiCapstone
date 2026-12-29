"""The hidden Admin view: a live cache dashboard, runtime metrics from the log file
(``src/web_app/metrics.py``), the pages in ``docs/``, the services ClariFi runs on with their
fallbacks (``src/web_app/services_view.py``), and the MCP server's tools, setup and use (``src/web_app/mcp_view.py``).

It exists only when ``ADMIN_PASSPHRASE`` is set. The Admin box at the bottom of the sidebar asks for
the passphrase; the right one adds an **Admin** tab for that browser session. The passphrase is
compared in constant time and never logged or shown.

The cache dashboard reads the process's caches (``src/data/cache.py``) live, in a fragment that
re-runs every ``admin.refresh_seconds``; counts start when the app starts. The helpers that turn the
caches' snapshots into tables (``summarize``, ``timeline_frame``, ``outcomes_frame``, ``entries_frame``)
are plain functions, tested without Streamlit.
"""
from __future__ import annotations

import base64
import gzip
import hmac
import html
import json
import posixpath
import re
import time
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from markdown_it import MarkdownIt

from src.core.config import Settings
from src.core.logger import log_event
from src.data import market_api, news_api
from src.data.cache import registered_caches
from src.web_app.components import CHART_PALETTE, metric_row
from src.web_app.mcp_view import render_mcp
from src.web_app.services_view import render_services
from src.web_app.metrics import render_metrics

DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"
# The docs pages in their nav-bar order; any other page in docs/ follows, by name.
DOCS_ORDER = ("index.html", "architecture-high-level.html", "agent-flow.html", "langgraph-compiled.html",
              "providers-and-fallbacks.html",
              "prompts-and-disclaimers.html", "config-report.html")
LOOKUP_EVENTS = ("hits", "misses", "expired")
EVENT_LABELS = {"hits": "Hit (fresh)", "misses": "Miss (not cached)", "expired": "Miss (expired)"}
EVENT_COLORS = {"hits": CHART_PALETTE[0], "misses": CHART_PALETTE[2], "expired": CHART_PALETTE[3]}
SOURCE_LABELS = {
    "cache": "Cache (fresh)",
    "alpha_vantage": "Alpha Vantage",
    "yfinance": "yfinance",
    "tavily": "Tavily",
    "expired_cache": "Expired cache (fallback)",
    "sample_fallback": "Sample data (fallback)",
    "sample_mock": "Sample data (mock mode)",
    "unavailable": "Unavailable",
}


# --------------------------------------------------------------------------- unlocking


def passphrase_matches(given: str, expected: str) -> bool:
    """Constant-time comparison; never true when no passphrase is configured."""
    if not expected or not given:
        return False
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def admin_unlocked(settings: Settings) -> bool:
    return settings.admin_enabled and bool(st.session_state.get("admin_unlocked"))


def _lock() -> None:
    st.session_state.admin_unlocked = False
    log_event("admin_locked")


def render_admin_box(settings: Settings) -> None:
    """The Admin box at the bottom of the sidebar (call inside ``st.sidebar``)."""
    with st.expander(":material/admin_panel_settings: Admin", expanded=False):
        if not settings.admin_enabled:
            st.caption("Off. Set `ADMIN_PASSPHRASE` in `.env` and restart the app to turn it on.")
            return
        if admin_unlocked(settings):
            st.caption("Unlocked for this session: see the **Admin** tab.")
            st.button("Lock", icon=":material/lock:", on_click=_lock, width="stretch")
            return
        with st.form("admin_unlock", clear_on_submit=True, border=False):
            given = st.text_input("Passphrase", type="password", key="admin_passphrase_input")
            submitted = st.form_submit_button("Unlock", icon=":material/lock_open:", width="stretch")
        if submitted:
            ok = passphrase_matches(given or "", settings.admin_passphrase)
            st.session_state.admin_unlocked = ok
            log_event("admin_unlock", level="INFO" if ok else "WARNING", result="ok" if ok else "wrong_passphrase")
            if ok:
                st.rerun()   # redraw the box with its Lock button; the Admin tab follows
            st.error("That passphrase isn't right.")


# --------------------------------------------------------------------------- the figures (no Streamlit)


def _rate(hits: int, lookups: int) -> float | None:
    return hits / lookups if lookups else None


def summarize(stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals across caches."""
    counts = {c: sum(s["counts"][c] for s in stats) for c in ("hits", "misses", "expired", "stale_served",
                                                               "writes", "evictions")}
    lookups = counts["hits"] + counts["misses"] + counts["expired"]
    return {**counts, "lookups": lookups, "hit_rate": _rate(counts["hits"], lookups),
            "entries": sum(s["entries"] for s in stats), "fresh_entries": sum(s["fresh_entries"] for s in stats),
            "since": min((s["since"] for s in stats), default=None)}


def timeline_frame(stats: list[dict[str, Any]], now: float, minutes: int) -> pd.DataFrame:
    """Lookups per minute over the last ``minutes``: columns minute (local time), cache, event, count.
    Every minute in the window appears, with zero counts, so the chart's axis doesn't jump."""
    start = (int(now) // 60 - minutes + 1) * 60
    rows: dict[tuple, int] = {}
    for s in stats:
        for t, event in s["events"]:
            if event in LOOKUP_EVENTS and t >= start:
                key = (int(t) // 60 * 60, s["name"], event)
                rows[key] = rows.get(key, 0) + 1
    minute_starts = [start + 60 * i for i in range(minutes)]
    data = [{"minute": datetime.fromtimestamp(m), "cache": s["name"], "event": e,
             "count": rows.get((m, s["name"], e), 0)}
            for m in minute_starts for s in stats for e in LOOKUP_EVENTS]
    return pd.DataFrame(data, columns=["minute", "cache", "event", "count"])


def outcomes_frame(stats: list[dict[str, Any]]) -> pd.DataFrame:
    """How each cache's client answered requests: columns cache, source, count (readable labels)."""
    data = [{"cache": s["name"], "source": SOURCE_LABELS.get(src, src), "count": n}
            for s in stats for src, n in sorted(s["outcomes"].items(), key=lambda kv: -kv[1])]
    return pd.DataFrame(data, columns=["cache", "source", "count"])


def per_cache_frame(stats: list[dict[str, Any]]) -> pd.DataFrame:
    data = []
    for s in stats:
        c = s["counts"]
        data.append({"Cache": s["name"], "Hit rate": None if s["hit_rate"] is None else round(100 * s["hit_rate"], 1),
                     "Lookups": s["lookups"], "Hits": c["hits"], "Misses": c["misses"], "Expired": c["expired"],
                     "Stale served": c["stale_served"], "Writes": c["writes"], "Evictions": c["evictions"],
                     "Entries": s["entries"], "Fresh entries": s["fresh_entries"],
                     "Fresh for (min)": round(s["ttl_seconds"] / 60, 1), "Max entries": s["max_entries"]})
    return pd.DataFrame(data)


def entries_frame(stats: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per key a cache holds or has counted, busiest first."""
    data = []
    for s in stats:
        for k in s["keys"]:
            data.append({
                "Cache": s["name"], "Key": k["key"],
                "State": "fresh" if k["fresh"] else "expired" if k["stored"] else "not stored",
                "Age (min)": None if k["age_seconds"] is None else round(k["age_seconds"] / 60, 1),
                "Expires in (min)": None if k["expires_in_seconds"] is None or not k["fresh"]
                else round(k["expires_in_seconds"] / 60, 1),
                "Hits": k["hits"], "Misses": k["misses"], "Expired": k["expired"],
                "Stale served": k["stale_served"], "Writes": k["writes"],
            })
    return pd.DataFrame(data, columns=["Cache", "Key", "State", "Age (min)", "Expires in (min)", "Hits",
                                       "Misses", "Expired", "Stale served", "Writes"])


# --------------------------------------------------------------------------- the docs pages (no Streamlit)


def docs_pages(docs_dir: Path = DOCS_DIR) -> list[Path]:
    pages = {p.name: p for p in docs_dir.glob("*.html")}
    ordered = [pages.pop(n) for n in DOCS_ORDER if n in pages]
    return ordered + [pages[n] for n in sorted(pages)]


def page_title(page: Path) -> str:
    m = re.search(r"<title>(.*?)</title>", page.read_text(encoding="utf-8"), flags=re.S | re.I)
    title = (m.group(1).strip() if m else page.stem).replace("ClariFi — ", "").replace("ClariFi - ", "")
    return title or page.stem


# ---- the docs viewer: every page in docs/ and the repo files they link to, with a router in the frame
#
# Inside the app a docs page sits in a sandboxed frame, where a link to another file can't load. So the
# viewer carries the pages with it (compressed) and follows links itself; the files on disk don't change,
# so they still work when opened straight from the folder.

REPO_ROOT = DOCS_DIR.parent
# Text files a docs page may link to, shown in the viewer: Markdown rendered, the rest as plain text.
VIEWABLE_SUFFIXES = {".html", ".md", ".py", ".yaml", ".yml", ".txt", ".ini", ".toml", ".json", ".cfg"}
VIEWABLE_NAMES = {".env.example", ".gitignore"}
_HREF_RE = re.compile(r"""href=\\?["']([^"'\\]+)\\?["']""")   # also href=\"…\" inside embedded JSON
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_HEADING_RE = re.compile(r"<h([1-6])>(.*?)</h\1>", flags=re.S)


def never_shown(rel: str) -> bool:
    """The secrets file and its backups never enter the viewer, whatever links to them."""
    name = PurePosixPath(rel).name
    return name == ".env" or name.startswith(".env.backup")


def viewable(rel: str) -> bool:
    p = PurePosixPath(rel)
    return not never_shown(rel) and (p.suffix.lower() in VIEWABLE_SUFFIXES or p.name in VIEWABLE_NAMES)


def resolve_link(base: str, href: str) -> str | None:
    """The repo-relative path an ``href`` on page ``base`` points to, or None (external, in-page, outside)."""
    if not href or href.startswith("#") or _SCHEME_RE.match(href):
        return None
    path = unquote(href.split("#", 1)[0].split("?", 1)[0])
    if not path or path.startswith("/"):
        return None
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(base), path))
    return None if joined.startswith("..") or joined == "." else joined


def _slug(heading_html: str) -> str:
    """GitHub's heading anchors: lowercase, punctuation dropped, spaces to hyphens."""
    text = html.unescape(re.sub(r"<[^>]+>", "", heading_html)).strip().lower()
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", text))


def _markdown_page(rel: str, text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)   # HTML isn't rendered; comments would show as text
    body = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"]).render(text)
    seen: dict[str, int] = {}

    def anchor(m: re.Match) -> str:
        slug = _slug(m.group(2))
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        return f'<h{m.group(1)} id="{slug if n == 0 else f"{slug}-{n}"}">{m.group(2)}</h{m.group(1)}>'

    return _wrap(rel, _HEADING_RE.sub(anchor, body), cls="md")


def _text_page(rel: str, text: str) -> str:
    return _wrap(rel, f"<pre><code>{html.escape(text)}</code></pre>", cls="code")


def _wrap(rel: str, body: str, cls: str) -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(rel)}</title>'
            f"<style>{_FILE_CSS}</style></head><body class=\"{cls}\"><p class=\"path\">{html.escape(rel)}</p>"
            f"{body}</body></html>")


_FILE_CSS = """
  :root { color-scheme: light dark; --ink: #1f2430; --muted: #5f6673; --line: #e1e4ea; --code: #f0f1f4; --a: #b45309; }
  @media (prefers-color-scheme: dark) { :root { --ink: #e8e9ec; --muted: #9aa0ab; --line: #343842; --code: #262a33; --a: #f0b35a; } }
  body { margin: 0 auto; max-width: 980px; padding: 18px 24px 48px; color: var(--ink); line-height: 1.6;
         font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; font-size: 15px; }
  a { color: var(--a); }
  .path { color: var(--muted); font: 12px ui-monospace, Consolas, monospace; margin: 0 0 12px; }
  code, pre { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.88em; }
  code { background: var(--code); border-radius: 4px; padding: 1px 5px; }
  pre { background: var(--code); border-radius: 8px; padding: 12px 14px; overflow-x: auto; line-height: 1.45; }
  pre code { background: none; padding: 0; }
  body.code pre { font-size: 12.5px; }
  table { border-collapse: collapse; margin: 12px 0; font-size: 0.92em; display: block; overflow-x: auto; }
  th, td { border: 1px solid var(--line); padding: 5px 10px; text-align: left; vertical-align: top; }
  blockquote { margin: 0; padding: 2px 14px; border-left: 3px solid var(--line); color: var(--muted); }
  h1, h2, h3 { line-height: 1.25; }
"""


def build_docs_bundle(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Every page in ``docs/`` and the viewable repo files reachable by links from them, as HTML by
    repo-relative path. Links are followed from HTML pages and rendered Markdown, never from code."""
    root = repo_root.resolve()
    queue = [f"docs/{p.name}" for p in docs_pages(repo_root / "docs")]
    bundle: dict[str, str] = {}
    while queue:
        rel = queue.pop(0)
        if rel in bundle or not viewable(rel):
            continue
        path = (root / rel).resolve()
        if not path.is_file() or root not in path.parents:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        suffix = PurePosixPath(rel).suffix.lower()
        page = text if suffix == ".html" else _markdown_page(rel, text) if suffix == ".md" else _text_page(rel, text)
        bundle[rel] = page
        if suffix in (".html", ".md"):
            queue.extend(t for t in (resolve_link(rel, h) for h in _HREF_RE.findall(page)) if t)
    return bundle


def viewer_html(bundle: dict[str, str], start: str) -> str:
    """One self-contained page: a toolbar, a frame, and the bundle (gzip + base64) with its router."""
    packed = base64.b64encode(gzip.compress(json.dumps(bundle).encode("utf-8"), mtime=0)).decode("ascii")
    return (VIEWER_TEMPLATE.replace("__START__", json.dumps(start)).replace("__HOME__", json.dumps("docs/index.html"))
            .replace("__BUNDLE__", packed))


VIEWER_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  :root { color-scheme: light dark; --ink: #1f2430; --muted: #5f6673; --line: #e1e4ea; --bg: #ffffff; --brand: #0F766E; }
  @media (prefers-color-scheme: dark) { :root { --ink: #e8e9ec; --muted: #9aa0ab; --line: #343842; --bg: #0e1117; --brand: #5EEAD4; } }
  html, body { margin: 0; height: 100%; background: var(--bg); color: var(--ink); font: 13px system-ui, sans-serif; }
  #bar { display: flex; gap: 8px; align-items: center; height: 38px; padding: 0 4px; border-bottom: 1px solid var(--line); }
  button { font: inherit; padding: 4px 10px; border-radius: 7px; border: 1px solid var(--line); background: transparent;
           color: var(--ink); cursor: pointer; }
  button:disabled { opacity: .4; cursor: default; }
  #where { color: var(--muted); font-family: ui-monospace, Consolas, monospace; font-size: 12px; overflow: hidden;
           text-overflow: ellipsis; white-space: nowrap; }
  #view { display: block; width: 100%; height: calc(100% - 39px); border: 0; }
  #note { position: fixed; left: 50%; bottom: 14px; transform: translateX(-50%); padding: 8px 14px; border-radius: 10px;
          background: var(--brand); color: #fff; box-shadow: 0 4px 14px rgba(0,0,0,.2); display: none; }
</style></head><body>
<div id="bar"><button id="back" disabled title="Back">← Back</button><button id="home">Docs home</button>
  <span id="where">Loading…</span></div>
<iframe id="view" title="ClariFi docs"></iframe>
<div id="note" role="status"></div>
<script>
(() => {
  const START = __START__, HOME = __HOME__, PACKED = "__BUNDLE__";
  const view = document.getElementById('view'), where = document.getElementById('where');
  const back = document.getElementById('back'), note = document.getElementById('note');
  let pages = {}, cur = null, hist = [];
  function toast(text) { note.textContent = text; note.style.display = 'block';
    clearTimeout(toast.t); toast.t = setTimeout(() => note.style.display = 'none', 4000); }
  function show(path, hash, push) {
    if (!(path in pages)) { toast(path + " isn't included in the app's docs viewer."); return; }
    if (push && cur) hist.push(cur);
    cur = path; where.textContent = path + (hash ? '#' + hash : ''); back.disabled = !hist.length;
    view.onload = () => {
      const doc = view.contentDocument;
      doc.addEventListener('click', follow, true);
      if (hash) jump(hash);
    };
    view.srcdoc = pages[path];
  }
  function jump(hash) {   // same-page anchor: the frame's own hash, so a page that routes on it follows
    try { view.contentWindow.location.hash = hash; } catch (e) {}
    const el = view.contentDocument.getElementById(hash); if (el) el.scrollIntoView();
    where.textContent = cur + (hash ? '#' + hash : '');
  }
  function follow(ev) {
    const a = ev.target.closest('a[href]'); if (!a) return;
    const href = a.getAttribute('href');
    if (/^(data|javascript):/i.test(href)) return;
    ev.preventDefault();
    if (href.startsWith('#')) { jump(decodeURIComponent(href.slice(1))); return; }   // a framed page's own
    // "#x" would resolve against this viewer's address and load the viewer inside itself.
    if (/^[a-z][a-z0-9+.-]*:/i.test(href)) { window.open(href, '_blank', 'noopener'); return; }
    const u = new URL(href, 'https://docs.invalid/' + cur);
    show(decodeURIComponent(u.pathname.slice(1)), decodeURIComponent(u.hash.slice(1)), true);
  }
  back.onclick = () => { if (hist.length) { const p = hist.pop(); cur = null; show(p, '', false); back.disabled = !hist.length; } };
  document.getElementById('home').onclick = () => show(HOME, '', true);
  const bytes = Uint8Array.from(atob(PACKED), c => c.charCodeAt(0));
  new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json()
    .then(p => { pages = p; show(START, '', false); })
    .catch(() => { where.textContent = 'The docs could not be unpacked in this browser.'; });
})();
</script>
</body></html>
"""


# --------------------------------------------------------------------------- the tab


ADMIN_PARTS = (":material/speed: Cache", ":material/monitoring: Metrics", ":material/description: Docs",
               ":material/lan: Services", ":material/cable: MCP")
CONFIG_REPORT_PAGE = "config-report.html"


def open_config_report() -> None:
    """The Services part's button: show Docs with the config report open (runs before the next rerun)."""
    st.session_state["admin_part"] = ADMIN_PARTS[2]
    st.session_state["admin_docs_page"] = CONFIG_REPORT_PAGE


def render_admin_tab(settings: Settings) -> None:
    st.markdown("#### :material/admin_panel_settings: Admin")
    st.caption("Visible only in this session, after the passphrase. Lock it from the Admin box in the sidebar.")
    # A selector, not tabs: only the chosen part runs, so the docs bundle is sent only when Docs is open
    # and the cache dashboard refreshes only while it's shown.
    part = st.segmented_control("Show", ADMIN_PARTS, default=ADMIN_PARTS[0], key="admin_part",
                                label_visibility="collapsed")
    if part and part.endswith("Docs"):
        _render_docs(settings)
    elif part and part.endswith("Services"):
        render_services(settings, SOURCE_LABELS, open_report=open_config_report,
                        report_ready=CONFIG_REPORT_PAGE in {p.name for p in docs_pages()})
    elif part and part.endswith("MCP"):
        render_mcp(settings)
    elif part and part.endswith("Metrics"):
        render_metrics(settings)
    else:
        _render_cache_dashboard(settings)


def _render_cache_dashboard(settings: Settings) -> None:
    # Create the shared clients if nobody has yet, so both caches appear before the first lookup.
    market_api.get_market_client()
    news_api.get_news_client()
    live = st.toggle(f"Live: refresh every {settings.admin_refresh_seconds} s", value=True, key="admin_cache_live")
    fragment = st.fragment(run_every=settings.admin_refresh_seconds if live else None)
    fragment(_cache_dashboard_body)(settings)


def _cache_dashboard_body(settings: Settings) -> None:
    caches = registered_caches()
    stats = [c.stats() for c in caches]
    names = [s["name"] for s in stats]
    chosen = st.multiselect("Caches", names, default=names, key="admin_cache_pick",
                            help="Each cache holds one kind of data. Every figure below follows this choice.")
    stats = [s for s in stats if s["name"] in chosen]
    now = time.time()
    total = summarize(stats)
    since = datetime.fromtimestamp(total["since"]).strftime("%H:%M:%S") if total["since"] else "—"
    st.caption(f"Updated {datetime.fromtimestamp(now).strftime('%H:%M:%S')} · counts since {since} "
               "(they start again when the app restarts) · shared by every session of this app.")
    modes = {name: settings.source_mode(name) for name in ("market", "news")}
    if "mock" in modes.values():
        mocked = ", ".join(n for n, m in modes.items() if m == "mock")
        st.info(f"Mock mode for {mocked}: those requests use sample data and skip the cache, so they show "
                "under *How requests were answered* only.", icon=":material/info:")

    metric_row({
        "Hit rate": {"value": "—" if total["hit_rate"] is None else f"{100 * total['hit_rate']:.0f}%",
                     "help": "Fresh hits ÷ lookups (hits + misses + expired)."},
        "Lookups": total["lookups"],
        "Hits": {"value": total["hits"], "help": "Each one is an API call saved."},
        "Misses": {"value": total["misses"] + total["expired"],
                   "help": f"{total['misses']} never cached · {total['expired']} expired"},
        "Stale served": {"value": total["stale_served"], "help": "Expired entries served because every live "
                         "source failed (labelled fallback)."},
        "Entries": {"value": f"{total['fresh_entries']} / {total['entries']}", "help": "Fresh / stored."},
    })

    left, right = st.columns([3, 2])
    with left:
        tl = timeline_frame(stats, now, settings.admin_chart_minutes)
        fig = go.Figure()
        for event in LOOKUP_EVENTS:
            per_minute = tl[tl["event"] == event].groupby("minute", as_index=False)["count"].sum()
            fig.add_trace(go.Bar(x=per_minute["minute"], y=per_minute["count"], name=EVENT_LABELS[event],
                                 marker_color=EVENT_COLORS[event],
                                 hovertemplate="%{x|%H:%M}: %{y} " + EVENT_LABELS[event].lower() + "<extra></extra>"))
        _layout(fig, f"Lookups per minute, last {settings.admin_chart_minutes} min", barmode="stack",
                yaxis_title="Lookups")
        st.plotly_chart(fig, width="stretch", key="admin_chart_timeline")
    with right:
        fig = go.Figure()
        for event in LOOKUP_EVENTS:
            fig.add_trace(go.Bar(y=[s["name"] for s in stats], x=[s["counts"][event] for s in stats],
                                 name=EVENT_LABELS[event], orientation="h", marker_color=EVENT_COLORS[event],
                                 hovertemplate="%{y}: %{x} " + EVENT_LABELS[event].lower() + "<extra></extra>"))
        _layout(fig, "Lookups by cache", barmode="stack", xaxis_title="Lookups")
        st.plotly_chart(fig, width="stretch", key="admin_chart_by_cache")

    out = outcomes_frame(stats)
    st.markdown("##### How requests were answered")
    if out.empty:
        st.caption("No requests yet. Look up a quote on the Markets tab, or ask the chat for news.")
    else:
        fig = go.Figure()
        for i, source in enumerate(dict.fromkeys(out["source"])):
            part = out[out["source"] == source]
            fig.add_trace(go.Bar(y=part["cache"], x=part["count"], name=source, orientation="h",
                                 marker_color=CHART_PALETTE[i % len(CHART_PALETTE)],
                                 hovertemplate="%{y}: %{x} from " + source + "<extra></extra>"))
        _layout(fig, None, barmode="stack", xaxis_title="Requests", height=90 + 46 * out["cache"].nunique())
        st.plotly_chart(fig, width="stretch", key="admin_chart_sources")

    with st.expander("Per cache", expanded=True):
        st.dataframe(per_cache_frame(stats), hide_index=True, width="stretch",
                     column_config={"Hit rate": st.column_config.ProgressColumn(
                         "Hit rate", format="%.0f%%", min_value=0, max_value=100)})
    entries = entries_frame(stats)
    with st.expander(f"Entries and keys ({len(entries)})", expanded=False):
        st.caption("Keys hold what was looked up (tickers, news searches). Shown here only, never logged.")
        st.dataframe(entries, hide_index=True, width="stretch")


def _layout(fig: go.Figure, title: str | None, *, height: int = 320, **axes: Any) -> None:
    fig.update_layout(
        title=title, height=height, bargap=0.25, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44 if title else 8, b=24, l=24, r=16), legend=dict(orientation="h", y=-0.2),
        **{k: dict(title=v) for k, v in {"xaxis": axes.get("xaxis_title"), "yaxis": axes.get("yaxis_title")}.items() if v},
        barmode=axes.get("barmode"),
    )


def _render_docs(settings: Settings) -> None:
    pages = docs_pages()
    if not pages:
        st.info("No pages in docs/.")
        return
    titles = {p.name: page_title(p) for p in pages}
    name = st.selectbox("Open page", list(titles), format_func=lambda n: f"{titles[n]}  ({n})", key="admin_docs_page")
    st.caption("Links between pages, and to the repo files they mention, open here; ← Back returns. "
               "Links to other sites open in a new tab.")
    components.html(_viewer(f"docs/{name}", _docs_signature()), height=900, scrolling=False)


def _docs_signature() -> tuple:
    """Changes whenever a page in docs/ changes, so the cached bundle is rebuilt after a regeneration."""
    return tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in docs_pages())


@st.cache_data(show_spinner=False, max_entries=8)
def _viewer(start: str, _signature: tuple) -> str:
    return viewer_html(build_docs_bundle(), start)
