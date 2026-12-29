"""Navigation between the pages in docs/: every page links to index.html and to every other page,
links to other documents resolve, and the two generators (config report, prompts page) keep both."""
from __future__ import annotations

import re
from html import escape as html_escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from src.core import config_report, prompts_report
from src.core.config import load_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"
# Every page the docs nav bar lists, in its order. A new page in docs/ is added here and to every bar.
PAGES = ["index.html", "architecture-high-level.html", "agent-flow.html", "langgraph-compiled.html",
         "providers-and-fallbacks.html", "prompts-and-disclaimers.html", "config-report.html"]
# Not in the nav bar: a tab on that page, which it marks as current.
UNDER = {"agent-flow.html": "architecture-high-level.html", "langgraph-compiled.html": "architecture-high-level.html"}
TAB_ONLY = set(UNDER)   # reached from the Architecture tabs: no card on index.html
HAND_WRITTEN = ["index.html", "architecture-high-level.html", "agent-flow.html", "langgraph-compiled.html",
                "providers-and-fallbacks.html"]
GENERATED_LOCAL = {"config-report.html"}   # gitignored: missing on a fresh clone, so only its own nav bar links to it
NAV_PAGES = [p for p in PAGES if p not in UNDER and p not in GENERATED_LOCAL]


class _Links(HTMLParser):
    """Collects hrefs, split into the docs nav bar's and the rest of the page's."""

    def __init__(self):
        super().__init__()
        self.nav: list[tuple[str, bool]] = []   # (href, is the current page)
        self.other: list[str] = []
        self._nav_depth = 0
        self._a_depth = 0
        self.nested_anchor = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "nav" and "docnav" in (a.get("class") or "").split():
            self._nav_depth += 1
        elif tag == "a":
            if self._a_depth:
                self.nested_anchor = True
            self._a_depth += 1
            href = a.get("href") or ""
            if self._nav_depth:
                self.nav.append((href, a.get("aria-current") == "page"))
            else:
                self.other.append(href)

    def handle_endtag(self, tag):
        if tag == "nav" and self._nav_depth:
            self._nav_depth -= 1
        elif tag == "a" and self._a_depth:
            self._a_depth -= 1


def _links(page_html: str) -> _Links:
    p = _Links()
    p.feed(page_html)
    return p


def _assert_nav(page_html: str, page_name: str) -> None:
    links = _links(page_html)
    expected = NAV_PAGES + [page_name] * (page_name in GENERATED_LOCAL)
    assert [href for href, _ in links.nav] == expected, f"{page_name}: nav bar should list every docs page"
    assert [href for href, current in links.nav if current] == [UNDER.get(page_name, page_name)], f"{page_name}: marks itself current"
    assert not links.nested_anchor, f"{page_name}: a link inside a link"


def _assert_links_resolve(hrefs: list[str], page_dir: Path, page_name: str) -> None:
    for href in hrefs:
        parts = urlsplit(href)
        if parts.scheme or not parts.path:      # external, or an in-page #anchor
            continue
        if Path(parts.path).name in GENERATED_LOCAL:
            continue
        target = (page_dir / unquote(parts.path)).resolve()
        assert target.is_file(), f"{page_name}: broken link {href}"
        assert target.name != ".env", f"{page_name}: must never link the secrets file"


# --------------------------------------------------------------------------- hand-written pages


@pytest.mark.parametrize("name", HAND_WRITTEN)
def test_hand_written_pages_carry_the_nav_bar_and_links_resolve(name):
    page = (DOCS / name).read_text(encoding="utf-8")
    _assert_nav(page, name)
    _assert_links_resolve([h for h, _ in _links(page).nav] + _links(page).other, DOCS, name)


def test_the_architecture_pages_share_one_tab_row():
    pages = [(DOCS / n).read_text(encoding="utf-8") for n in ("architecture-high-level.html", "agent-flow.html", "langgraph-compiled.html")]
    rows = [re.search(r'<nav class="archtabs".*?</nav>', p, re.S).group(0) for p in pages]
    styles = [re.search(r"/\* architecture-tabs:start.*?architecture-tabs:end \*/", p, re.S).group(0) for p in pages]
    assert len({row.replace(' aria-current="page"', "") for row in rows}) == 1, "the tab rows differ"
    assert len(set(styles)) == 1, "the tab styles differ"
    current = [re.findall(r'href="([^"]+)" aria-current="page"', row) for row in rows]
    assert current == [["architecture-high-level.html"], [], ["langgraph-compiled.html"]]   # agent-flow.html sets its own by script
    for view in re.findall(r'href="agent-flow\.html#(\w+)"', rows[1]):
        assert f'id="view-{view}"' in pages[1], f"no #{view} view on agent-flow.html"


def test_the_agent_state_section_traces_real_actions():
    """Its "Trace it" links open an action on agent-flow.html, which silently shows its first action for an unknown id."""
    state = (DOCS / "langgraph-compiled.html").read_text(encoding="utf-8").split('id="state"')[1]
    flow = (DOCS / "agent-flow.html").read_text(encoding="utf-8")
    traced = re.findall(r'class="trace" href="agent-flow\.html#([\w-]+)"', state)
    assert traced and [t for t in traced if f'{{id: "{t}"' not in flow] == []
    assert "langgraph-compiled.html#state" in flow   # the section's old address, agent-flow.html#state, forwards here


def test_the_langgraph_page_draws_the_compiled_graph():
    """The diagram is drawn by hand, so adding or removing a node or an edge in ``build_graph`` means redrawing it."""
    from src.workflow.workflow import build_graph

    page = (DOCS / "langgraph-compiled.html").read_text(encoding="utf-8")
    graph = build_graph().get_graph()
    assert sorted(re.findall(r'data-node="(\w+)"', page)) == sorted(graph.nodes)
    assert sorted(re.findall(r'data-edge="(\w+) (\w+)"', page)) == sorted((e.source, e.target) for e in graph.edges)


@pytest.mark.parametrize("path", sorted(p for p in DOCS.glob("*.html") if p.name not in GENERATED_LOCAL), ids=lambda p: p.name)
def test_committed_pages_never_link_the_generated_config_report(path):
    """The file isn't in the repo, so a link to it is broken on a fresh clone. The Admin tab opens it instead."""
    links = _links(path.read_text(encoding="utf-8"))
    hrefs = [h for h, _ in links.nav] + links.other
    assert not [h for h in hrefs if Path(urlsplit(h).path).name in GENERATED_LOCAL]


def test_index_links_every_docs_page_as_a_card_except_the_tab_only_ones():
    hrefs = _links((DOCS / "index.html").read_text(encoding="utf-8")).other
    for name in [*(p for p in PAGES[1:] if p not in GENERATED_LOCAL | TAB_ONLY), *(p.name for p in DOCS.glob("*.md"))]:
        assert name in hrefs, f"index.html has no card for {name}"
    assert not TAB_ONLY & set(hrefs), "a tab-only page has a card on index.html"


def test_every_html_page_in_docs_is_in_the_nav_list():
    on_disk = {p.name for p in DOCS.glob("*.html")}
    assert on_disk - set(PAGES) == set(), "a docs page is missing from the nav bar (and PAGES)"


@pytest.mark.parametrize("name", HAND_WRITTEN)
def test_named_documents_are_links_not_plain_text(name):
    """A repo document named in visible text (e.g. README.md) sits inside a link."""
    page = (DOCS / name).read_text(encoding="utf-8")
    body = re.sub(r"<(svg|style|script)\b.*?</\1>", "", page, flags=re.S)
    body = re.sub(r"<a\b[^>]*>.*?</a>", "", body, flags=re.S)   # drop linked text
    body = re.sub(r"<code>.*?</code>", "", body, flags=re.S)    # commands and code paths
    text = re.sub(r"<[^>]+>", " ", body)
    names = {"README.md", "configuration.md", *PAGES}
    unlinked = sorted(n for n in names if re.search(rf"(?<![\w./-]){re.escape(n)}", text))
    assert unlinked == [], f"{name}: unlinked document names {unlinked}"


# --------------------------------------------------------------------------- Markdown pages


def _anchors(markdown: str) -> set[str]:
    """The #anchors GitHub gives a page's headings."""
    markdown = re.sub(r"```.*?```", "", markdown, flags=re.S)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", markdown, flags=re.M)}


@pytest.mark.parametrize("path", [REPO_ROOT / "README.md", *sorted(DOCS.glob("*.md"))], ids=lambda p: p.name)
def test_markdown_links_and_anchors_resolve(path):
    text = path.read_text(encoding="utf-8")
    hrefs = re.findall(r"\]\(([^)\s]+)\)", text)
    _assert_links_resolve(hrefs, path.parent, path.name)
    for href in hrefs:
        parts = urlsplit(href)
        target = (path.parent / parts.path).resolve() if parts.path else path
        if parts.fragment and not parts.scheme and target.suffix == ".md":
            assert parts.fragment in _anchors(target.read_text(encoding="utf-8")), f"{path.name}: no heading for {href}"


# --------------------------------------------------------------------------- config report generator


def test_config_report_page_has_the_nav_bar_and_its_links_resolve(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("", encoding="utf-8")
    settings = load_settings(environ={}, config_path=cfg, env_file=None)
    page = config_report.render_html(config_report.build_report(settings, environ={}, env_file=None, config_path=cfg))
    _assert_nav(page, "config-report.html")
    links = _links(page)
    assert "configuration.md" in links.other
    _assert_links_resolve([h for h, _ in links.nav] + links.other, DOCS, "config-report.html")


# --------------------------------------------------------------------------- prompts and disclaimers page


def test_prompts_page_has_the_nav_bar_and_its_links_resolve():
    page = prompts_report.render_html()
    _assert_nav(page, "prompts-and-disclaimers.html")
    links = _links(page)
    _assert_links_resolve([h for h, _ in links.nav] + links.other, DOCS, "prompts-and-disclaimers.html")


def test_committed_prompts_page_matches_the_code():
    """The page is generated from the prompts and rules the app runs. After changing one, run
    ``python -m src.core.prompts_report``."""
    committed = (DOCS / "prompts-and-disclaimers.html").read_text(encoding="utf-8")
    assert committed == prompts_report.render_html(), "out of date: run python -m src.core.prompts_report"


def test_prompts_page_shows_every_prompt_and_every_note_rule():
    from src.core import base_agent
    from src.core.disclaimers import GENERAL_DISCLAIMER, MARKET_DISCLAIMER, NOTE_RULES, TAX_DISCLAIMER

    page = prompts_report.render_html()
    texts = [text for _, prompts in prompts_report.agent_prompts() for p in prompts for _, text in p.parts]
    texts += [text for p in prompts_report.support_prompts() for _, text in p.parts]
    texts += [base_agent.EDUCATION_RULES, *base_agent.LEVEL_RULES.values(), GENERAL_DISCLAIMER, MARKET_DISCLAIMER, TAX_DISCLAIMER]
    texts += [rule.text for rule in NOTE_RULES]
    for text in texts:
        assert html_escape(text.strip(), quote=False) in page, text[:60]
    assert [name for name, _ in prompts_report.agent_prompts()] == [
        "Finance Q&A", "Portfolio Analysis", "Market Analysis", "Goal Planning", "News Synthesizer", "Tax Education"]


def test_prompts_page_lists_every_system_prompt_in_the_code():
    """A new SystemMessage in src/ needs its prompt on the page: count the prompt constants each one uses."""
    shown = " ".join(p.source for _, prompts in prompts_report.agent_prompts() for p in prompts)
    shown += " ".join(p.source for p in prompts_report.support_prompts())
    used = set()
    for path in (REPO_ROOT / "src").rglob("*.py"):
        for call in re.findall(r"SystemMessage\(content=([^\n]+)", path.read_text(encoding="utf-8")):
            used |= set(re.findall(r"\b[A-Z][A-Z_]*_INSTRUCTIONS\b", call))
    used |= {"FINANCE_QA_INSTRUCTIONS", "ANALYZE_INSTRUCTIONS", "EXTRACT_INSTRUCTIONS", "CLASSIFY_INSTRUCTIONS"}   # via a variable
    assert used and all(name in shown for name in used), sorted(n for n in used if n not in shown)


def test_prompts_report_command_writes_checks_and_opens(tmp_path, monkeypatch, capsys):
    page = tmp_path / "prompts-and-disclaimers.html"
    monkeypatch.setattr(prompts_report, "PAGE", page)
    opened = []
    monkeypatch.setattr(prompts_report.webbrowser, "open", opened.append)
    assert prompts_report.main(["--check"]) == 1 and "out of date" in capsys.readouterr().out   # no page yet
    assert not page.exists()                                                                   # --check writes nothing
    assert prompts_report.main(["--open"]) == 0 and page.read_text(encoding="utf-8") == prompts_report.render_html()
    assert opened == [page.resolve().as_uri()]
    assert prompts_report.main(["--check"]) == 0 and "up to date" in capsys.readouterr().out
    page.write_text("old", encoding="utf-8")
    assert prompts_report.main(["--check"]) == 1

# --------------------------------------------------------------------------- ClariFi branding on every page


def _between(text: str, start: str, end: str) -> str:
    """The whitespace-normalised text between two markers (exactly one pair expected)."""
    assert text.count(start) == 1 and text.count(end) == 1, f"expected one {start!r} … {end!r} block"
    return " ".join(text[text.index(start) + len(start):text.index(end)].split())


def _brand_parts(page: str) -> tuple[str, str, str]:
    """(brand markup, brand CSS, favicon link) of a docs page."""
    favicon = re.findall(r'<link rel="icon"[^>]*>', page)
    assert len(favicon) == 1, "one favicon link"
    return (_between(page, "<!-- clarifi-brand:start -->", "<!-- clarifi-brand:end -->"),
            _between(page, "/* clarifi-brand:start", "/* clarifi-brand:end */"), favicon[0])


def _branded_pages(tmp_path) -> dict[str, str]:
    cfg = tmp_path / "config.yaml"
    cfg.write_text("", encoding="utf-8")
    settings = load_settings(environ={}, config_path=cfg, env_file=None)
    pages = {name: (DOCS / name).read_text(encoding="utf-8") for name in HAND_WRITTEN}
    pages["config-report.html"] = config_report.render_html(
        config_report.build_report(settings, environ={}, env_file=None, config_path=cfg))
    pages["prompts-and-disclaimers.html"] = prompts_report.render_html()
    return pages


def test_every_docs_page_carries_the_same_clarifi_brand_bar(tmp_path):
    pages = _branded_pages(tmp_path)
    assert sorted(pages) == sorted(PAGES)
    parts = {name: _brand_parts(page) for name, page in pages.items()}
    reference = parts["index.html"]
    for name, got in parts.items():
        assert got == reference, f"{name}: brand bar, brand CSS or favicon differs from index.html"
        page = pages[name]
        bar = page.index('<div class="docbar">')
        assert bar < page.index("<!-- clarifi-brand:start -->") < page.index('<nav class="docnav"')   # brand, then nav
    markup = reference[0]
    assert 'class="docbrand" href="index.html"' in markup and "ClariFi" in markup and "Financial Literacy Coach" in markup


def test_docs_logo_and_colours_match_the_app():
    from src.web_app.components import BRAND_COLORS, BRAND_LOGO_SVG

    markup, css, favicon = _brand_parts((DOCS / "index.html").read_text(encoding="utf-8"))

    def shape(svg: str) -> list:
        """The drawing itself: paths, rect, circle and gradient colours, ignoring ids and size."""
        return (re.findall(r'\bd="([^"]+)"', svg) + re.findall(r'stop-color="([^"]+)"', svg)
                + re.findall(r"<rect ([^>]*?)fill", svg) + re.findall(r"<circle ([^/]*)", svg))

    assert shape(markup) == shape(BRAND_LOGO_SVG)
    assert shape(unquote(favicon).replace("'", '"')) == shape(BRAND_LOGO_SVG)
    assert f"--brand: {BRAND_COLORS['teal']}" in css                     # Clarity Teal, the app's primary
    assert "rgba(15, 118, 110, 0.10), rgba(217, 119, 6, 0.08)" in css      # the app banner's gradient
