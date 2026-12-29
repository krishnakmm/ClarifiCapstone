"""The link checklist: building the page and applying its results."""
from __future__ import annotations

import json
import re
import shutil

import pytest

from src.core.config import get_settings
from src.rag import link_checklist as lc
from src.rag.articles import ARTICLES_DIR, LINK_ONLY_SITES, load_articles

# Pages no article links to yet: the real articles gain links as the user checks them.
INV = "https://www.investopedia.com/terms/d/dividendyield.asp"
BOG = "https://www.bogleheads.org/wiki/Dividend_yield"
OLD = "https://www.investopedia.com/terms/b/bond.asp"
CATS = get_settings().kb_categories


@pytest.fixture
def kb(tmp_path):
    root = tmp_path / "kb"
    shutil.copytree(ARTICLES_DIR, root)
    return root


def _article(root, article_id):
    return next(a for a in load_articles(CATS, root)[0] if a.id == article_id)


def _apply(root, **articles):
    return lc.apply_results({"articles": {k.replace("_", "-"): v for k, v in articles.items()}}, CATS, root)


@pytest.mark.parametrize("url, cleaned", [
    (f"  {INV}?utm_source=x#top ", INV),
    ("https://WWW.Investopedia.com/terms/d/dividend.asp", "https://www.investopedia.com/terms/d/dividend.asp"),
    (BOG, BOG),
])
def test_a_pasted_address_is_cleaned(url, cleaned):
    assert lc.clean_url(url) == cleaned


@pytest.mark.parametrize("url, message", [
    ("", "not an https"),
    ("http://www.investopedia.com/terms/d/dividend.asp", "not an https"),
    ("https://notinvestopedia.com/a", "not an https"),
    ("https://www.google.com/url?q=https://www.investopedia.com/a", "not an https"),
    ("javascript:alert(1)", "not an https"),
    ("https://[bad", "not a web address"),
    ("https://www.investopedia.com/", "home or search page"),
    ("https://www.investopedia.com/search?q=x", "home or search page"),
    ("https://www.investopedia.com/a b", "contains a space"),
    ("https://www.bogleheads.org/forum/viewtopic.php?t=1", "forum posts"),
])
def test_an_unusable_address_is_refused_with_a_reason(url, message):
    with pytest.raises(lc.ChecklistError, match=message):
        lc.clean_url(url)


def test_every_link_only_site_has_a_publisher_name():
    assert set(lc.PUBLISHERS) == set(LINK_ONLY_SITES)


def test_links_are_added_to_further_reading_and_nothing_else_changes(kb):
    before, path = _article(kb, "dividends"), next(kb.rglob("dividends.md"))
    old_text = path.read_text(encoding="utf-8")
    out = _apply(kb, dividends={"add": [{"url": INV, "title": 'Dividends: "What" & \\ Why'}, {"url": BOG, "title": ""}]})
    after = _article(kb, "dividends")
    assert len(out.added) == 2 and not out.skipped
    assert after.further_reading[:-2] == before.further_reading
    inv, bog = after.further_reading[-2:]
    assert (inv.title, inv.publisher, inv.url) == ('Dividends: "What" & \\ Why', "Investopedia", INV)
    assert (bog.title, bog.publisher) == (before.title, "Bogleheads Wiki")          # no title given
    assert after.references == before.references and after.body == before.body
    strip = lambda t: lc._BLOCK_RE.sub("", t)                                        # noqa: E731
    assert strip(path.read_text(encoding="utf-8")) == strip(old_text)


def test_applying_twice_adds_nothing_more(kb):
    entry = {"add": [{"url": INV, "title": "Dividend"}]}
    _apply(kb, dividends=entry)
    first = next(kb.rglob("dividends.md")).read_bytes()
    out = _apply(kb, dividends={"add": [{"url": INV.replace("www.", "") + "?x=1"}]})
    assert not out.added and "already linked" in out.skipped[0]
    assert next(kb.rglob("dividends.md")).read_bytes() == first


@pytest.mark.parametrize("status, removed", [("broken", True), ("not_relevant", True), ("works", False), ("", False)])
def test_only_links_marked_bad_are_removed(kb, status, removed):
    before = _article(kb, "what-is-a-bond").further_reading
    out = _apply(kb, what_is_a_bond={"checked": {OLD: status}})
    after = _article(kb, "what-is-a-bond").further_reading
    assert bool(out.removed) is removed and (OLD not in [k.url for k in after]) is removed
    assert len(before) - len(after) == int(removed)


def test_a_link_to_an_official_site_is_never_removed(kb):
    article = _article(kb, "dividends")
    urls = [k.url for k in (*article.references, *article.further_reading)
            if not any(site in k.url for site in LINK_ONLY_SITES)]
    assert not _apply(kb, dividends={"checked": dict.fromkeys(urls, "broken")}).removed
    assert _article(kb, "dividends") == article


def test_removing_the_last_link_and_adding_to_an_article_without_any(kb):
    path = next(kb.rglob("dividends.md"))
    path.write_bytes(lc._replace_further_reading(path.read_text(encoding="utf-8"), ()).replace("\n", "\r\n").encode())
    assert _article(kb, "dividends").further_reading == ()
    _apply(kb, dividends={"add": [{"url": INV}]})
    assert [k.url for k in _article(kb, "dividends").further_reading] == [INV]
    assert b"\n" not in path.read_bytes().replace(b"\r\n", b"")                     # line endings are kept
    _apply(kb, dividends={"checked": {INV: "broken"}})
    assert _article(kb, "dividends").further_reading == () and b"further_reading" not in path.read_bytes()


def test_one_bad_entry_does_not_stop_the_rest_and_notes_are_reported(kb):
    out = _apply(kb, no_such={"add": []}, dividends={"add": ["x", {"url": "https://example.com/a"}, {"url": INV}],
                                                     "note": "  page is\nslow "})
    assert len(out.skipped) == 3 and len(out.added) == 1
    assert out.notes == ["dividends: page is slow"]


def test_a_file_that_would_no_longer_load_is_put_back(kb, monkeypatch):
    path = next(kb.rglob("dividends.md"))
    before = path.read_bytes()
    monkeypatch.setattr(lc, "_replace_further_reading", lambda text, links: "broken")
    out = _apply(kb, dividends={"add": [{"url": INV}]})
    assert not out.added and "dividends.md" in out.skipped[0] and path.read_bytes() == before


@pytest.mark.parametrize("results", [None, [], {}, {"articles": []}])
def test_a_file_that_is_not_a_checklist_is_refused(kb, results):
    with pytest.raises(lc.ChecklistError, match="isn't a results file"):
        lc.apply_results(results, CATS, kb)


def test_the_page_holds_every_article_and_its_restricted_links():
    articles = load_articles(CATS)[0]
    page = lc.render_page(articles)
    data = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))
    assert [r["id"] for r in data] == [a.id for a in articles]
    links = {k["url"] for r in data for k in r["links"]}
    assert OLD in links and all(lc.link_site(u) for u in links)


def test_the_page_explains_the_job_to_the_checker_and_the_sender():
    page = lc.render_page(load_articles(CATS)[0])
    tabs = re.findall(r'role="tab" id="([\w-]+)" aria-controls="(\w+)"', page)
    assert [panel for _, panel in tabs] == ["how", "check", "sender"]
    for tab, panel in tabs:
        assert re.search(rf'id="{panel}" role="tabpanel" aria-labelledby="{tab}"', page)
    how, sender = (re.search(rf'<main id="{p}".*?</main>', page, re.S).group(0) for p in ("how", "sender"))
    assert "by hand" in how and "link-checklist-results.json" in how
    assert "link_checklist --apply" in sender and "link-checklist.html" in sender
    assert '.venv\\Scripts\\python.exe' in sender   # single backslashes, as typed in a terminal
    assert not re.search(r'(?:src|href)="http', page)   # nothing loaded from elsewhere: the file works on its own


def test_article_text_cannot_break_out_of_the_page_data():
    from dataclasses import replace
    article = replace(load_articles(CATS)[0][0], title="</script><script>alert(1)</script>")
    assert "<script>alert(1)" not in lc.render_page([article])


def test_the_command_builds_the_page_and_applies_results(tmp_path, capsys, monkeypatch, kb):
    opened = []
    monkeypatch.setattr(lc.webbrowser, "open", opened.append)
    out = tmp_path / "new" / "page.html"
    assert lc.main(["--out", str(out), "--open"]) == 0
    assert out.exists() and opened == [out.resolve().as_uri()]
    assert "articles" in capsys.readouterr().out

    results = tmp_path / "r.json"
    results.write_text(json.dumps({"articles": {"dividends": {"add": [{"url": INV}]}}}), encoding="utf-8")
    real = lc.apply_results
    monkeypatch.setattr(lc, "apply_results", lambda data, cats: real(data, cats, kb))   # never the real articles
    assert lc.main(["--apply", str(results)]) == 0
    assert "Added: 1" in capsys.readouterr().out
    results.write_text("not json", encoding="utf-8")
    assert lc.main(["--apply", str(results)]) == 1 and "Nothing changed" in capsys.readouterr().err
    assert lc.main(["--apply", str(tmp_path / "missing.json")]) == 1


def test_a_file_the_loader_refuses_is_named_when_building(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(lc, "load_articles", lambda cats: ([], ["bad.md: no text"]))
    assert lc.main(["--out", str(tmp_path / "p.html")]) == 0
    assert "left out bad.md" in capsys.readouterr().err
