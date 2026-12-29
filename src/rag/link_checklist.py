"""Checklist for links to sites that refuse automated requests, such as Investopedia and Bogleheads.

A person finds and checks those links; this script only does the paperwork and never contacts a site.

Run from the repo root:

    python -m src.rag.link_checklist --open          # builds logs/link-checklist.html and opens it
    python -m src.rag.link_checklist --apply FILE    # puts the results saved from the page into the articles

The page explains the job in its own tabs, for the person checking and for whoever sends it to them, so it can
be handed to someone without the repo. It lists every article with search links for both sites, a status for each link it already has to
a link-only site, and boxes for new links. Answers stay in the browser until "Save results" downloads them
as a JSON file. Applying it changes only ``further_reading``, and the same file can be applied twice safely.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import webbrowser
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from src.core.config import get_settings
from src.rag.articles import ARTICLES_DIR, LINK_ONLY_SITES, Article, ArticleError, Link, load_article, load_articles

OUT_PATH = Path(__file__).resolve().parents[2] / "logs" / "link-checklist.html"   # logs/ is gitignored
PUBLISHERS = {"investopedia.com": "Investopedia", "bogleheads.org": "Bogleheads Wiki", "finra.org": "FINRA",
              "openstax.org": "OpenStax"}
REMOVE_STATUSES = ("broken", "not_relevant")

_BLOCK_RE = re.compile(r"^further_reading:.*\n(?:[ \t]+.*\n|-.*\n)*", re.M)


class ChecklistError(ValueError):
    """A results file or link that can't be used; the message says why."""


@dataclass
class Outcome:
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- links


def link_site(url: str) -> str | None:
    """The link-only site a URL belongs to, or None."""
    host = (urlsplit(url).hostname or "").lower()
    return next((s for s in LINK_ONLY_SITES if host == s or host.endswith("." + s)), None)


def clean_url(url: str) -> str:
    """A pasted page address without its tracking query and #fragment, or ``ChecklistError``."""
    try:
        parts = urlsplit(url.strip())
        site = link_site(url.strip())
    except ValueError as exc:
        raise ChecklistError(f"not a web address: {url}") from exc
    if parts.scheme != "https" or not site:
        raise ChecklistError(f"not an https:// page on {', '.join(PUBLISHERS.values())}: {url}")
    if re.search(r"\s", parts.path):
        raise ChecklistError(f"the address contains a space: {url}")
    if parts.path.strip("/") in ("", "search", "wiki"):
        raise ChecklistError(f"this is a home or search page, not an article: {url}")
    if site == "bogleheads.org" and not parts.path.startswith("/wiki/"):
        raise ChecklistError(f"only Bogleheads wiki pages (/wiki/...) can be added, not forum posts: {url}")
    return urlunsplit(("https", parts.netloc.lower(), parts.path, "", ""))


def _same(url: str) -> str:
    parts = urlsplit(url)
    return (parts.hostname or "").lower().removeprefix("www.") + parts.path.rstrip("/")


# --------------------------------------------------------------------------- applying results


def _replace_further_reading(text: str, links: Sequence[Link]) -> str:
    """The article file's text with its ``further_reading`` replaced; nothing else changes."""
    newline = "\r\n" if "\r\n" in text else "\n"
    text = text.replace("\r\n", "\n")
    end = text.index("\n---\n", 4) + 1
    header, rest = text[:end], text[end:]
    block = ""
    if links:
        quote = lambda s: json.dumps(s, ensure_ascii=False)   # noqa: E731  (a JSON string is valid YAML)
        block = "further_reading:\n" + "".join(
            f"  - title: {quote(k.title)}\n    publisher: {k.publisher}\n    url: {k.url}\n" for k in links)
    if _BLOCK_RE.search(header):
        header = _BLOCK_RE.sub(lambda _: block, header, count=1)
    else:
        header = header.replace("\nlast_reviewed:", f"\n{block}last_reviewed:", 1)
    return (header + rest).replace("\n", newline)


def _article_path(article: Article, root: Path) -> Path:
    return next(root.rglob(f"{article.id}.md"))


def _write(article: Article, links: Sequence[Link], categories: Sequence[str], root: Path) -> None:
    """Save the new links, putting the file back as it was if the article no longer loads."""
    path = _article_path(article, root)
    before = path.read_bytes()
    path.write_bytes(_replace_further_reading(before.decode("utf-8"), links).encode("utf-8"))
    try:
        if load_article(path, categories, root).further_reading != tuple(links):
            raise ArticleError(f"{path.name}: the links didn't save as expected")
    except ArticleError:
        path.write_bytes(before)
        raise


def apply_results(results: Any, categories: Sequence[str], root: Path = ARTICLES_DIR) -> Outcome:
    """Add and remove further-reading links. One bad entry is skipped with a reason; the rest still apply."""
    entries = results.get("articles") if isinstance(results, Mapping) else None
    if not isinstance(entries, Mapping):
        raise ChecklistError("this isn't a results file saved from the link checklist")
    articles = {a.id: a for a in load_articles(categories, root)[0]}
    out = Outcome()
    for article_id, entry in entries.items():
        article = articles.get(article_id)
        if article is None or not isinstance(entry, Mapping):
            out.skipped.append(f"{article_id}: no such article")
            continue
        links, added, removed = list(article.further_reading), [], []
        checked = entry.get("checked")
        for url, status in (checked.items() if isinstance(checked, Mapping) else ()):
            keep = [k for k in links if k.url != url]
            if status in REMOVE_STATUSES and link_site(url) and len(keep) < len(links):
                links = keep
                removed.append(f"{article_id}: {url} ({status.replace('_', ' ')})")
        new = entry.get("add")
        for item in (new if isinstance(new, list) else ()):
            try:
                if not isinstance(item, Mapping):
                    raise ChecklistError("a new link must have a url and a title")
                url = clean_url(str(item.get("url") or ""))
                if any(_same(k.url) == _same(url) for k in (*article.references, *links)):
                    raise ChecklistError(f"already linked: {url}")
            except ChecklistError as exc:
                out.skipped.append(f"{article_id}: {exc}")
                continue
            title = " ".join(str(item.get("title") or "").split()) or article.title
            links.append(Link(title, PUBLISHERS[link_site(url)], url))
            added.append(f"{article_id}: {url}")
        if added or removed:
            try:
                _write(article, links, categories, root)
            except ArticleError as exc:
                out.skipped.append(str(exc))
            else:
                out.added += added
                out.removed += removed
        note = " ".join(str(entry.get("note") or "").split())
        if note:
            out.notes.append(f"{article_id}: {note}")
    return out


# --------------------------------------------------------------------------- the page


def checklist_rows(articles: Sequence[Article]) -> list[dict[str, Any]]:
    return [{
        "id": a.id, "title": a.title, "group": f"{a.topic} › {a.category}", "summary": a.summary, "body": a.body,
        "links": [{"title": k.title, "publisher": k.publisher, "url": k.url}
                  for k in a.further_reading if link_site(k.url)],
    } for a in articles]


def render_page(articles: Sequence[Article]) -> str:
    data = json.dumps(checklist_rows(articles), ensure_ascii=False).replace("<", "\\u003c")
    return _PAGE.replace("__DATA__", data)


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>ClariFi link checklist</title>
<style>
  :root { color-scheme: light dark; --bg:#fff; --fg:#0f172a; --dim:#526072; --line:#d5dde3; --card:#f7faf9;
          --brand:#0f766e; --bad:#b42318; }
  @media (prefers-color-scheme: dark) { :root { --bg:#0e1717; --fg:#e6eeee; --dim:#a3b3b5; --line:#2c3c3d;
          --card:#152122; --brand:#5eead4; --bad:#fda29b; } }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, "Segoe UI", sans-serif; }
  main, .bar > div { max-width:980px; margin:0 auto; padding:0 20px; }
  h1 { font-size:1.5rem; margin:24px 0 6px; } h2 { font-size:1.1rem; margin:30px 0 8px; } h3 { font-size:1rem; margin:0; }
  .bar { position:sticky; top:0; z-index:1; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 0; }
  .bar > div { display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin:0 0 12px; }
  .card.done { opacity:.65; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:10px; }
  .dim { color:var(--dim); } .err { color:var(--bad); font-size:.9rem; width:100%; } .err:empty { display:none; }
  a { color:var(--brand); overflow-wrap:anywhere; }
  button, select, input[type=text], input[type=url], input[type=search] { font:inherit; color:inherit; background:var(--bg);
          border:1px solid var(--line); border-radius:7px; padding:5px 10px; }
  button { cursor:pointer; } button.main { background:#0f766e; border-color:#0f766e; color:#fff; }
  :focus-visible { outline:2px solid var(--brand); outline-offset:1px; }
  .url { flex:2 1 320px; } .name { flex:1 1 200px; } .note { flex:1 1 100%; }
  .site { width:100px; } label { cursor:pointer; }
  [hidden] { display:none !important; }
  .tabs { display:flex; flex-wrap:wrap; gap:4px; border-bottom:1px solid var(--line); margin:14px 0 16px; }
  .tabs button { border:0; border-bottom:3px solid transparent; border-radius:0; padding:8px 14px; color:var(--dim); }
  .tabs [aria-selected=true] { color:var(--brand); border-color:var(--brand); font-weight:600; }
  #how, #sender { padding-bottom:40px; } #how li, #sender li { margin:4px 0; }
  #how h3, #sender h3 { margin:20px 0 8px; }
  code, .code { font-family:Consolas, ui-monospace, monospace; font-size:.92em; }
  pre.code { background:var(--card); border:1px solid var(--line); border-radius:7px; padding:10px 12px; overflow-wrap:anywhere; }
  #message { font-family:inherit; font-size:1em; }
  table { border-collapse:collapse; width:100%; } th, td { border:1px solid var(--line); padding:7px 10px; text-align:left; overflow-wrap:anywhere; }
  details { margin-top:8px; } pre { white-space:pre-wrap; font:inherit; margin:8px 0 0; }
</style>
</head>
<body>
<main>
  <h1>Link checklist</h1>
  <div class="tabs" role="tablist" aria-label="Sections">
    <button role="tab" id="tab-how" aria-controls="how" aria-selected="true">Instructions</button>
    <button role="tab" id="tab-check" aria-controls="check" aria-selected="false" tabindex="-1">Checklist</button>
    <button role="tab" id="tab-sender" aria-controls="sender" aria-selected="false" tabindex="-1">For the sender</button>
  </div>
</main>

<main id="how" role="tabpanel" aria-labelledby="tab-how">
  <h2>What this is</h2>
  <p>This page lists <span data-n="articles"></span> short articles that teach beginners about investing. Please check
     the reading links some of them already have, and find new ones on Investopedia and the Bogleheads wiki.
     You need only this file, a browser such as Chrome or Edge, and the internet.</p>
  <h2>Before you start</h2>
  <ul>
    <li>Save this file on your computer and open it from there, not from an email preview.</li>
    <li>Your answers are kept only in this browser. Use the same computer and browser each time, and not a private window.</li>
    <li>If you were also sent a <code>link-checklist-results.json</code> file, open the <strong>Checklist</strong> tab,
        choose <strong>Load saved results</strong> and pick that file. Do this first: it replaces any answers already on the page.</li>
  </ul>
  <h2>1. Check the existing links</h2>
  <ol>
    <li>In the <strong>Checklist</strong> tab, set the filter to <strong>With links to check</strong>. There are
        <span data-n="links"></span> links.</li>
    <li>Open each link and choose <strong>Works</strong>, <strong>Broken</strong> or <strong>Not relevant</strong>.</li>
  </ol>
  <h2>2. Find new links</h2>
  <ol>
    <li>Set the filter to <strong>Not done yet</strong>.</li>
    <li>For each article, choose <strong>Search Investopedia</strong> and <strong>Search Bogleheads</strong>. Each opens
        a Google search of that site in a new tab.</li>
    <li>If a page fits, paste its address and its title. If nothing fits, leave the boxes empty.</li>
    <li>Tick <strong>Done</strong>, even when nothing fits.</li>
  </ol>
  <p>If you're short of time, start with the topics beginners look up most: index funds, diversification, P/E ratio,
     rebalancing and dollar-cost averaging.</p>
  <h3>When does a page fit?</h3>
  <ul>
    <li>It covers the same subject as the article. Choose <strong>Read the article</strong> to compare.</li>
    <li>It's a full article, not a search page, forum post or product review.</li>
    <li>It doesn't disagree with our article. If it does, leave it out and say what differs in the note.</li>
  </ul>
  <p class="card"><strong>Please do this by hand.</strong> Don't use scripts, browser extensions or AI tools that visit
     the sites for you. Those sites don't allow it.</p>
  <h2>3. Send your results</h2>
  <ol>
    <li>Choose <strong>Save results</strong> at the end of each sitting, as a backup. It downloads
        <code>link-checklist-results.json</code>, usually to your Downloads folder.</li>
    <li>When you finish, save once more and send back the newest of those files. Your browser may have named it
        <code>link-checklist-results (1).json</code>, or with a higher number.</li>
  </ol>
  <p>Send only that file, not this page: the page file doesn't contain your answers. A partly finished one is useful too.</p>
  <p><button class="main" id="start">Open the checklist</button></p>
</main>

<main id="sender" role="tabpanel" aria-labelledby="tab-sender" hidden>
  <p class="dim">For the person who asked for the check. If you're doing the checking, you can skip this tab.</p>
  <h2>1. Send</h2>
  <table>
    <tr><th></th><th>File</th><th>Where it is</th></tr>
    <tr><th>Send</th><td><code>link-checklist.html</code> (this page)</td><td>The <code>logs</code> folder of the ClariFi repo</td></tr>
    <tr><th>Get back</th><td><code>link-checklist-results.json</code></td><td>The checker's Downloads folder</td></tr>
  </table>
  <ul>
    <li>If the articles have changed since this page was built, rebuild it first, from the repo root:
      <pre class="code">.venv\Scripts\python.exe -m src.rag.link_checklist --open</pre></li>
    <li>If you've already filled in some answers, choose <strong>Save results</strong> and send that file too.</li>
    <li>If your email blocks <code>.html</code> files, zip it or share it through a cloud drive.</li>
    <li>Nothing else is needed: not the repo, Python or any keys.</li>
  </ul>
  <h3>Message to send with it</h3>
  <pre class="code" id="message">Hi, could you help me check some reading links for my project?

Please save the attached link-checklist.html on your computer and open it in Chrome or Edge. The Instructions tab explains what to do. You need only a browser.

When you finish, choose Save results and send me the newest link-checklist-results.json from your Downloads folder. A partly finished file is useful too.

Thank you!</pre>
  <p><button id="copy">Copy message</button> <span id="copied" class="dim" role="status"></span></p>
  <h2>2. When the results come back</h2>
  <ol>
    <li>Save the file in your Downloads folder. You don't need to open or edit it.</li>
    <li>Ask your AI assistant, in the repo: <strong>"apply my link checklist results from Downloads"</strong>. Or run this
        yourself, from the repo root, with the file's real path:
      <pre class="code">.venv\Scripts\python.exe -m src.rag.link_checklist --apply "C:\path\to\link-checklist-results.json"</pre></li>
    <li>Read what it reports:
      <ul>
        <li><strong>Added</strong> and <strong>Removed</strong>: the links that changed.</li>
        <li><strong>Skipped</strong>: entries it couldn't use, with the reason.</li>
        <li><strong>Notes</strong>: the checker's comments. If a page disagrees with an article, check whether the article needs fixing.</li>
      </ul></li>
    <li>Check that only <code>further_reading</code> changed, and run the tests:
      <pre class="code">git diff -- src/data/knowledge_base
.venv\Scripts\python.exe -m pytest tests/test_knowledge.py tests/test_link_checklist.py</pre></li>
    <li>Refresh the app and open one or two changed articles in the Knowledge tab.</li>
    <li>Commit the change when you're ready.</li>
  </ol>
  <p>You can apply a partial file now and a fuller one later: links already added aren't added twice. To look through the
     answers first, choose <strong>Load saved results</strong> in the Checklist tab.</p>
</main>

<div id="check" role="tabpanel" aria-labelledby="tab-check" hidden>
<div class="bar"><div>
  <strong id="progress" role="status"></strong>
  <input type="search" id="find" placeholder="Filter articles" aria-label="Filter articles">
  <select id="show" aria-label="Which articles to show">
    <option value="all">All articles</option><option value="todo">Not done yet</option>
    <option value="links">With links to check</option>
  </select>
  <button class="main" id="save">Save results</button>
  <button id="load">Load saved results</button>
  <input type="file" id="file" accept=".json,application/json" hidden>
</div></div>
<main id="list"></main>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const KEY = "clarifi-link-checklist";
const SITES = [["Investopedia", "investopedia.com", "investopedia.com"], ["Bogleheads", "bogleheads.org", "bogleheads.org/wiki"]];
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { state = {}; }

function el(tag, props, ...kids) {
  const n = Object.assign(document.createElement(tag), props || {});
  n.append(...kids); return n;
}
function entry(id) { return state[id] || (state[id] = {checked: {}, add: {}, note: "", done: false}); }
function store() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); }
  catch (e) { document.getElementById("progress").textContent = "This browser isn't keeping answers: save results often."; return; }
  progress();
}
function progress() {
  const done = DATA.filter(a => state[a.id] && state[a.id].done).length;
  document.getElementById("progress").textContent = `${done} of ${DATA.length} done`;
}
function problem(url, site) {
  if (!url) return "";
  let u; try { u = new URL(url); } catch (e) { return "This isn't a full web address."; }
  if (u.protocol !== "https:") return "The address must start with https://";
  if (u.hostname !== site && !u.hostname.endsWith("." + site)) return `This isn't a page on ${site}.`;
  if (["", "search", "wiki"].includes(u.pathname.replace(/^\/+|\/+$/g, ""))) return "This is a home or search page, not an article.";
  if (site === "bogleheads.org" && !u.pathname.startsWith("/wiki/")) return "Only wiki pages can be added, not forum posts.";
  return "";
}
function card(a) {
  const e = entry(a.id);
  const box = el("section", {className: "card" + (e.done ? " done" : ""), id: "a-" + a.id});
  box.append(el("h3", {textContent: a.title}), el("div", {className: "dim", textContent: a.summary}));
  box.append(el("details", {}, el("summary", {textContent: "Read the article"}), el("pre", {textContent: a.body})));
  for (const k of a.links) {
    const pick = el("select", {ariaLabel: `Status of ${k.title} on ${k.publisher}`});
    for (const [v, t] of [["", "Not checked"], ["works", "Works"], ["broken", "Broken: remove it"], ["not_relevant", "Not relevant: remove it"]])
      pick.append(el("option", {value: v, textContent: t}));
    pick.value = e.checked[k.url] || "";
    pick.onchange = () => { if (pick.value) e.checked[k.url] = pick.value; else delete e.checked[k.url]; store(); };
    box.append(el("div", {className: "row"}, el("span", {className: "dim", textContent: "Existing link:"}),
      el("a", {href: k.url, target: "_blank", rel: "noopener noreferrer", textContent: `${k.title} (${k.publisher})`}), pick));
  }
  for (const [name, site, scope] of SITES) {
    const saved = e.add[site] || (e.add[site] = {url: "", title: ""});
    const query = "https://www.google.com/search?q=" + encodeURIComponent(`site:${scope} ${a.title}`);
    const url = el("input", {type: "url", className: "url", value: saved.url, placeholder: `${name} page address`, ariaLabel: `${name} page address for ${a.title}`});
    const title = el("input", {type: "text", className: "name", value: saved.title, placeholder: "Page title", ariaLabel: `${name} page title for ${a.title}`});
    const err = el("div", {className: "err", textContent: problem(saved.url, site)});
    url.oninput = () => { saved.url = url.value.trim(); err.textContent = problem(saved.url, site); store(); };
    title.oninput = () => { saved.title = title.value; store(); };
    box.append(el("div", {className: "row"},
      el("a", {href: query, target: "_blank", rel: "noopener noreferrer", textContent: `Search ${name}`}), url, title, err));
  }
  const note = el("input", {type: "text", className: "note", value: e.note, placeholder: "Note, such as a problem with a link (optional)", ariaLabel: `Note for ${a.title}`});
  note.oninput = () => { e.note = note.value; store(); };
  const done = el("input", {type: "checkbox", checked: e.done});
  done.onchange = () => { e.done = done.checked; box.classList.toggle("done", e.done); store(); };
  box.append(el("div", {className: "row"}, note, el("label", {}, done, " Done")));
  return box;
}
function draw() {
  const words = document.getElementById("find").value.toLowerCase().split(/\s+/).filter(Boolean);
  const show = document.getElementById("show").value;
  const list = document.getElementById("list"); list.replaceChildren();
  let group = "";
  for (const a of DATA) {
    const text = `${a.title} ${a.group} ${a.summary}`.toLowerCase();
    if (!words.every(w => text.includes(w))) continue;
    if (show === "todo" && state[a.id] && state[a.id].done) continue;
    if (show === "links" && !a.links.length) continue;
    if (a.group !== group) { group = a.group; list.append(el("h2", {textContent: group})); }
    list.append(card(a));
  }
  if (!list.children.length) list.append(el("p", {className: "dim", textContent: "No articles match."}));
  progress();
}
function results() {
  const articles = {};
  for (const a of DATA) {
    const e = state[a.id]; if (!e) continue;
    const add = SITES.map(([, site]) => e.add[site]).filter(x => x && x.url).map(x => ({url: x.url, title: x.title.trim()}));
    if (add.length || Object.keys(e.checked).length || e.note.trim() || e.done)
      articles[a.id] = {checked: e.checked, add, note: e.note.trim(), done: e.done};
  }
  return {articles};
}
function restore(saved) {
  const next = {};
  for (const [id, e] of Object.entries(saved.articles)) {
    const add = {};
    for (const x of e.add || []) for (const [, site] of SITES) if (!problem(x.url, site)) add[site] = {url: x.url, title: x.title || ""};
    next[id] = {checked: e.checked || {}, add, note: e.note || "", done: !!e.done};
  }
  state = next; store(); draw();
}
document.getElementById("save").onclick = () => {
  const blob = new Blob([JSON.stringify(results(), null, 2)], {type: "application/json"});
  const a = el("a", {href: URL.createObjectURL(blob), download: "link-checklist-results.json"});
  document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
document.getElementById("load").onclick = () => document.getElementById("file").click();
document.getElementById("file").onchange = async ev => {
  const f = ev.target.files[0]; ev.target.value = ""; if (!f) return;
  let saved; try { saved = JSON.parse(await f.text()); } catch (e) { saved = null; }
  if (!saved || typeof saved.articles !== "object" || !saved.articles) { alert("That file isn't a saved link checklist."); return; }
  if (confirm("Replace the answers on this page with the ones in the file?")) restore(saved);
};
document.getElementById("find").oninput = draw;
document.getElementById("show").onchange = draw;

const TABS = [...document.querySelectorAll("[role=tab]")];
function showTab(tab) {
  for (const t of TABS) {
    const on = t === tab;
    t.setAttribute("aria-selected", on); t.tabIndex = on ? 0 : -1;
    document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
  }
}
TABS.forEach((t, i) => {
  t.onclick = () => showTab(t);
  t.onkeydown = ev => {
    const step = {ArrowRight: 1, ArrowLeft: -1}[ev.key]; if (!step) return;
    const next = TABS[(i + step + TABS.length) % TABS.length]; showTab(next); next.focus();
  };
});
document.getElementById("start").onclick = () => { showTab(document.getElementById("tab-check")); scrollTo(0, 0); };
document.getElementById("copy").onclick = async () => {
  const box = document.getElementById("message"), said = document.getElementById("copied");
  try { await navigator.clipboard.writeText(box.textContent); said.textContent = "Copied."; }
  catch (e) { getSelection().selectAllChildren(box); said.textContent = "Selected: press Ctrl+C to copy."; }
};
const COUNTS = {articles: DATA.length, links: DATA.reduce((n, a) => n + a.links.length, 0)};
for (const n of document.querySelectorAll("[data-n]")) n.textContent = COUNTS[n.dataset.n];
// Someone coming back to their answers goes straight to the list; draw() adds empty entries, so look for real ones first.
const started = Object.keys(results().articles).length > 0;
draw();
if (started) showTab(document.getElementById("tab-check"));
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- command line


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the link checklist page, or apply its saved results.")
    parser.add_argument("--apply", type=Path, metavar="FILE", help="results file saved from the page")
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="where to write the page")
    args = parser.parse_args(argv)
    categories = get_settings().kb_categories

    if args.apply:
        try:
            outcome = apply_results(json.loads(args.apply.read_text(encoding="utf-8")), categories)
        except (OSError, ValueError) as exc:   # ChecklistError and bad JSON are ValueErrors
            print(f"Nothing changed: {exc}", file=sys.stderr)
            return 1
        for name, lines in vars(outcome).items():
            print(f"{name.capitalize()}: {len(lines)}")
            for line in lines:
                print(f"  {line}")
        return 0

    articles, problems = load_articles(categories)
    for problem in problems:
        print(f"warning: left out {problem}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_page(articles), encoding="utf-8")
    print(f"Wrote {args.out}\n  {len(articles)} articles, "
          f"{sum(len(r['links']) for r in checklist_rows(articles))} existing links to check")
    if args.open:
        webbrowser.open(args.out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
