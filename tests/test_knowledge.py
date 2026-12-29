"""The curated knowledge base and the Knowledge tab."""
from __future__ import annotations

import re
from collections import Counter

import pytest

from src.core.config import get_settings
from src.rag.articles import (
    LINK_ONLY_SITES,
    TOPICS,
    ArticleError,
    article_files,
    filter_articles,
    folder_name,
    load_article,
    load_articles,
)
from src.web_app.components import CHAT_TAB, KNOWLEDGE_TAB
from tests.test_app import _new

CATEGORIES = ("Stocks", "ETFs & Mutual Funds", "Retirement Accounts")

GOOD = """---
id: {id}
title: {title}
topic: {topic}
category: {category}
subcategory: Basics
summary: A short summary.
keywords: [alpha, beta]
references:
  - {{title: Source page, publisher: Investor.gov (SEC), url: "{url}"}}
further_reading:
  - {{title: More, publisher: Investopedia, url: "https://www.investopedia.com/x"}}
last_reviewed: 2026-12-19
---

## Key points

- It costs $5, or $6 with tax.
"""


def _write(root, name="one", topic="Finance Q&A", category="Stocks", title="One", url="https://www.investor.gov/a",
           folder=None, edit=lambda t: t):
    top = {v: k for k, v in TOPICS.items()}.get(topic, "finance-qa")
    path = root / (folder or f"{top}/{folder_name(category)}") / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(edit(GOOD.format(id=name, title=title, topic=topic, category=category, url=url)), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- the shipped articles


def shipped():
    articles, problems = load_articles(get_settings().kb_categories)
    assert problems == []
    return articles


def test_every_shipped_article_is_valid_and_both_topics_are_covered():
    articles = shipped()
    assert len(articles) == len(article_files()) >= 100
    assert {a.topic for a in articles} == set(TOPICS.values())
    assert {a.category for a in articles} == set(get_settings().kb_categories)   # no empty category


def test_shipped_articles_are_short_and_start_with_key_points():
    for a in shipped():
        assert 250 <= len(a.body.split()) <= 900, a.id          # a couple of pages at most
        assert a.body.startswith("## Key points"), a.id
        assert len(a.keywords) >= 5, a.id


def test_shipped_articles_never_cite_a_link_only_site():
    for a in shipped():
        for ref in a.references:
            assert not any(site in ref.url for site in LINK_ONLY_SITES), (a.id, ref.url)


def test_articles_quoting_yearly_tax_limits_name_the_tax_year():
    for a in shipped():
        if re.search(r"tax year \d{4}", a.body):
            assert a.tax_year and f"tax year {a.tax_year}" in a.body.replace("*", "").lower(), a.id


# --------------------------------------------------------------------------- reading and checking


def test_a_good_article_loads_with_its_grouping_and_links(tmp_path):
    a = load_article(_write(tmp_path, category="ETFs & Mutual Funds"), CATEGORIES, tmp_path)
    assert (a.id, a.topic, a.category, a.subcategory) == ("one", "Finance Q&A", "ETFs & Mutual Funds", "Basics")
    assert a.keywords == ("alpha", "beta") and a.references[0].url == "https://www.investor.gov/a"
    assert a.further_reading[0].publisher == "Investopedia" and a.tax_year is None


@pytest.mark.parametrize("change, message", [
    (dict(edit=lambda t: t.replace("---\n", "", 1)), "must start with a header"),
    (dict(edit=lambda t: t.replace("title: One", "title: [unclosed")), "one.md:"),
    (dict(edit=lambda t: "---\n- a list\n---\nbody"), "the header must be a list of `name: value`"),
    (dict(edit=lambda t: t.replace("id: one", "id: two")), "`id` must match the file name"),
    (dict(edit=lambda t: t.replace("title: One", "title: ''")), "`title` must be text"),
    (dict(category="Crypto"), "isn't in config.yaml"),
    (dict(folder="tax-education/stocks"), "the folder doesn't match"),
    (dict(folder="finance-qa"), "the folder doesn't match"),
    (dict(edit=lambda t: t.replace("[alpha, beta]", "[]")), "`keywords` must be a list"),
    (dict(edit=lambda t: re.sub(r"references:\n.*\n", "", t)), "`references` must name at least one source"),
    (dict(edit=lambda t: re.sub(r"references:\n.*\n", "references: [a page]\n", t)), "must be a list of links"),
    (dict(url="http://www.investor.gov/a"), "isn't a full https:// address"),
    (dict(url="https://www.investopedia.com/terms/e/etf.asp"), "only be listed under `further_reading`"),
    (dict(url="https://bogleheads.org/wiki/ETF"), "only be listed under `further_reading`"),
    (dict(edit=lambda t: t.replace("2026-12-19", "soon")), "`last_reviewed` must be a date"),
    (dict(edit=lambda t: t.replace("last_reviewed", "tax_year: this year\nlast_reviewed")), "`tax_year` must be a year"),
    (dict(edit=lambda t: t.split("## Key points")[0]), "the article has no text"),
])
def test_a_bad_article_is_refused_with_its_file_name_and_reason(tmp_path, change, message):
    path = _write(tmp_path, **change)
    with pytest.raises(ArticleError) as err:
        load_article(path, CATEGORIES, tmp_path)
    assert str(err.value).startswith("one.md: ") and message in str(err.value)


def test_a_site_that_only_looks_similar_is_not_blocked(tmp_path):
    assert load_article(_write(tmp_path, url="https://notfinra.org/a"), CATEGORIES, tmp_path).references


def test_one_bad_file_does_not_hide_the_others_and_ids_are_unique(tmp_path):
    _write(tmp_path, "good")
    _write(tmp_path, "bad", category="Crypto")
    _write(tmp_path, "good", topic="Tax Education", category="Retirement Accounts")   # same id, another folder
    articles, problems = load_articles(CATEGORIES, tmp_path)
    assert [a.id for a in articles] == ["good"]
    assert len(problems) == 2 and any(p.startswith("bad.md: ") for p in problems)
    assert any("already uses the id" in p for p in problems)


def test_articles_follow_topic_then_config_order(tmp_path):
    _write(tmp_path, "c", topic="Tax Education", category="Retirement Accounts")
    _write(tmp_path, "b", category="ETFs & Mutual Funds")
    _write(tmp_path, "a2", category="Stocks", title="Zebra")
    _write(tmp_path, "a1", category="Stocks", title="apple")
    assert [a.id for a in load_articles(CATEGORIES, tmp_path)[0]] == ["a1", "a2", "b", "c"]


def test_an_empty_folder_has_no_articles(tmp_path):
    assert load_articles(CATEGORIES, tmp_path) == ([], [])


def test_filters_combine_and_every_word_must_match():
    articles = shipped()
    ids = lambda **kw: {a.id for a in filter_articles(articles, **kw)}   # noqa: E731
    assert ids() == {a.id for a in articles}
    assert ids(topic="Tax Education") == {a.id for a in articles if a.topic == "Tax Education"} != set()
    assert ids(categories=["Stocks", "Bonds"]) == {a.id for a in articles if a.category in ("Stocks", "Bonds")}
    both = ids(text="ROTH vesting")                                     # both words, any case
    assert "401k-vs-ira" in both and both == ids(text="roth") & ids(text="vesting")
    assert both < ids(text="vesting")                                   # the second word narrowed it
    assert ids(text="markowitz", topic="Tax Education") == set()


# --------------------------------------------------------------------------- the tab


def _app(**state):
    """The app with the Knowledge tab open, unless ``main_tabs`` says otherwise."""
    at = _new(20)
    for key, value in {"main_tabs": KNOWLEDGE_TAB, **state}.items():
        at.session_state[key] = value
    at.run()
    assert not at.exception
    return at


def _tab(at):
    return next(t for t in at.tabs if "Knowledge" in t.label)


def _titles(at):
    return [b.label for b in _tab(at).button if (b.key or "").startswith("knowledge_article_")]


def _titles_of(**filters):
    return [a.title for a in filter_articles(shipped(), **filters)]


def test_the_tab_groups_every_article_by_topic_and_category():
    at = _app()
    articles = shipped()
    assert _titles(at) == [a.title for a in articles]
    headings = [m.value for m in _tab(at).markdown if m.value.startswith("#### ")]
    assert [h.split(": ")[-1] for h in headings] == ["Finance Q&A", "Tax Education"]
    category_groups = [e for e in _tab(at).expander if not e.label.startswith("Glossary")]
    groups = [e.label for e in category_groups]
    counts = Counter(a.category for a in articles)
    assert groups == [f"{c} ({counts[c]})" for c in dict.fromkeys(a.category for a in articles)]
    for group in category_groups:                                        # each subcategory is one block
        subheadings = [m.value for m in group.markdown if m.value.startswith("**")]
        assert subheadings and len(subheadings) == len(set(subheadings)), group.label
    assert not any(e.proto.expanded for e in _tab(at).expander)          # a compact list to start with


def test_a_note_beside_the_search_label_points_questions_to_chat():
    at = _app()
    values = [m.value for m in _tab(at).markdown]
    label = values.index("Search articles")
    assert "Ask in your own words on the" in values[label + 1]
    assert "Chat tab" in at.button(key="tab_link_to_chat").label
    assert at.text_input(key="knowledge_search_input").label == "Search articles"   # kept for screen readers


def test_the_chat_link_opens_the_chat_tab_and_keeps_the_session():
    at = _app(main_tabs=":material/menu_book: Knowledge")
    at.text_input(key="knowledge_search_input").set_value("etf").run()
    assert at.session_state["main_tabs"] == ":material/menu_book: Knowledge"   # a rerun stays on the tab
    at.button(key="tab_link_to_chat").click().run()
    assert not at.exception
    assert at.session_state["main_tabs"] == CHAT_TAB and CHAT_TAB in [t.label for t in at.tabs]
    assert at.session_state["profile_saved"] and at.text_input(key="knowledge_search_input").value == "etf"


def test_the_chat_tab_links_to_the_knowledge_tab_and_keeps_the_chat():
    at = _app(main_tabs=CHAT_TAB)
    at.button(key="example_q_0").click().run()
    chat = next(t for t in at.tabs if t.label == CHAT_TAB)
    assert any("Prefer to read?" in m.value for m in chat.markdown)
    at.button(key="tab_link_to_knowledge").click().run()
    assert not at.exception and at.session_state["main_tabs"] == KNOWLEDGE_TAB
    assert len(at.session_state["chat_history"]) == 2


def test_a_tab_that_has_gone_falls_back_to_the_first():
    at = _app(main_tabs=":material/admin_panel_settings: Admin")          # Admin is locked
    assert at.session_state["main_tabs"] == at.tabs[0].label


def test_the_list_is_drawn_only_while_the_tab_is_open_and_the_filters_are_kept():
    at = _app()
    at.text_input(key="knowledge_search_input").set_value("vesting").run()
    found = _titles(at)
    at.session_state["main_tabs"] = CHAT_TAB
    at.run()
    assert not at.exception and found and _titles(at) == [] and not _tab(at).expander
    assert at.text_input(key="knowledge_search_input").value == "vesting"
    at.session_state["main_tabs"] = KNOWLEDGE_TAB
    at.run()
    assert _titles(at) == found


def test_filters_narrow_the_list_open_the_groups_and_clear():
    at = _app()
    at.segmented_control(key="knowledge_topic").set_value("Tax Education").run()
    assert _titles(at) == _titles_of(topic="Tax Education") and all(e.proto.expanded for e in _tab(at).expander)
    pills = next(p for p in _tab(at).get("button_group") if p.key == "knowledge_categories")
    assert list(pills.options) == ["Retirement Accounts", "Investment Taxes"]   # only this topic's categories

    at.text_input(key="knowledge_search_input").set_value("vesting").run()
    found = _titles_of(text="vesting", topic="Tax Education")
    assert _titles(at) == found and "401(k) vs. IRA" in found
    assert any(f"Showing {len(found)} of {len(shipped())}" in c.value for c in _tab(at).caption)
    at.text_input(key="knowledge_search_input").set_value("zzzz").run()
    assert any("No articles match" in i.value for i in _tab(at).info)

    at.button(key="knowledge_clear").click().run()
    assert not at.exception and len(_titles(at)) == len(shipped())


def test_a_category_of_the_other_topic_is_dropped_when_the_topic_changes():
    at = _app(knowledge_categories=["Stocks"])
    assert _titles(at) == _titles_of(categories=["Stocks"])
    at.segmented_control(key="knowledge_topic").set_value("Tax Education").run()
    assert not at.exception and _titles(at) == _titles_of(topic="Tax Education")


def test_opening_an_article_shows_it_whole_and_back_keeps_the_filters():
    at = _app()
    at.text_input(key="knowledge_search_input").set_value("roth ira").run()
    at.button(key="knowledge_article_roth-vs-traditional-ira").click().run()
    assert not at.exception
    tab = _tab(at)
    assert [s.value for s in tab.subheader] == ["Roth vs. Traditional IRA"] and _titles(at) == []
    text = "\n".join(m.value for m in tab.markdown)
    assert "**Keywords:** ira, roth ira" in text
    assert "](https://www.irs.gov/retirement-plans/traditional-and-roth-iras) — IRS" in text
    assert "**Further reading**" in text and "investopedia.com" in text
    assert r"**\$7,500**" in text and not re.search(r"(?<!\\)\$", text)   # money, never a formula
    assert "Tax rules change every year" in text                          # the tax disclaimer
    captions = [c.value for c in tab.caption]
    assert "Tax Education › Retirement Accounts › IRAs" in captions
    assert "Last reviewed December 19, 2026 · Figures are for tax year 2026" in captions
    assert any("wasn't based on them" in c for c in captions)

    at.button(key="knowledge_back").click().run()
    assert at.text_input(key="knowledge_search_input").value == "roth ira"
    assert "Roth vs. Traditional IRA" in _titles(at)


def test_an_article_without_further_reading_leaves_that_section_out(monkeypatch, tmp_path):
    from src.rag import articles
    _write(tmp_path, edit=lambda t: re.sub(r"further_reading:\n.*\n", "", t))
    monkeypatch.setattr(articles, "ARTICLES_DIR", tmp_path)
    at = _app(knowledge_open="one")
    assert [s.value for s in _tab(at).subheader] == ["One"]
    assert not any("Further reading" in m.value for m in _tab(at).markdown)


def test_an_open_article_that_no_longer_exists_falls_back_to_the_list():
    at = _app(knowledge_open="deleted-article")
    assert len(_titles(at)) == len(shipped())


def test_no_articles_gives_a_friendly_message(monkeypatch, tmp_path):
    from src.rag import articles
    monkeypatch.setattr(articles, "ARTICLES_DIR", tmp_path)
    at = _app()
    assert any("No articles are available yet" in i.value for i in _tab(at).info)


def test_a_bad_file_is_logged_and_the_rest_still_show(monkeypatch, tmp_path):
    from src.rag import articles
    from src.web_app import knowledge
    _write(tmp_path, "good")
    _write(tmp_path, "bad", url="https://www.investopedia.com/x")
    monkeypatch.setattr(articles, "ARTICLES_DIR", tmp_path)
    events = []
    monkeypatch.setattr(knowledge, "log_event", lambda event, **fields: events.append((event, fields)))
    found = knowledge._read_articles.__wrapped__((2, 0.0), CATEGORIES)
    assert [a.id for a in found] == ["good"]
    assert events[0][0] == "article_skipped" and events[0][1]["error"] == "article_invalid"
    assert events[0][1]["detail"].startswith("bad.md: ")


def test_editing_an_article_changes_the_fingerprint(monkeypatch, tmp_path):
    import os

    from src.rag import articles
    from src.web_app import knowledge
    monkeypatch.setattr(articles, "ARTICLES_DIR", tmp_path)
    assert knowledge._fingerprint() == (0, 0.0)
    path = _write(tmp_path)
    before = knowledge._fingerprint()
    os.utime(path, (before[1] + 10, before[1] + 10))
    assert knowledge._fingerprint() != before


def test_the_router_only_uses_categories_that_exist():
    from src.workflow.router import _AGENT_RULES, _FINANCE_QA_KEYWORDS
    known = set(get_settings().kb_categories)
    used = {c for _, _, c in _AGENT_RULES if c} | {c for _, c in _FINANCE_QA_KEYWORDS}
    assert used <= known                                                 # a typo would silently lose the filter


# --------------------------------------------------------------------------- the glossary


def _glossary(at):
    return next(e for e in _tab(at).expander if e.label.startswith("Glossary"))


def test_the_glossary_section_lists_every_term_and_follows_the_filters():
    from src.rag.articles import filter_glossary, load_glossary

    terms, problems, warnings = load_glossary(get_settings().kb_categories)
    assert len(terms) == 165 and problems == [] and warnings == []
    at = _app()
    section = _glossary(at)
    assert section.label == "Glossary (165 terms)" and not section.proto.expanded
    assert sum(m.value.startswith("**") for m in section.markdown) == 165

    at.text_input(key="knowledge_search_input").set_value("vesting").run()
    section = _glossary(at)
    found = filter_glossary(terms, "vesting")
    assert section.label == f"Glossary ({len(found)} of 165 terms)" and section.proto.expanded and len(found) > 1
    assert any(m.value.startswith("**Vesting**: ") for m in section.markdown)
    at.segmented_control(key="knowledge_topic").set_value("Tax Education").run()
    assert _glossary(at).label == f"Glossary ({len(filter_glossary(terms, 'vesting', 'Tax Education'))} of 165 terms)"
    at.text_input(key="knowledge_search_input").set_value("zzzz").run()
    assert _glossary(at).label == "Glossary (0 of 165 terms)"
    assert any("No glossary terms match" in c.value for c in _glossary(at).caption)


def test_a_glossary_term_links_to_the_articles_that_explain_it():
    at = _app()
    at.text_input(key="knowledge_search_input").set_value("vesting").run()
    links = [b for b in _glossary(at).button if b.key.startswith("knowledge_glossary_vesting_")]
    assert [b.label for b in links] == ["Read more: Employer Match and Vesting"]
    at.button(key="knowledge_glossary_vesting_employer-match-and-vesting").click().run()
    assert not at.exception and [s.value for s in _tab(at).subheader] == ["Employer Match and Vesting"]
    at.button(key="knowledge_back").click().run()
    assert at.text_input(key="knowledge_search_input").value == "vesting"   # back keeps the filters


def test_a_glossary_term_naming_a_missing_article_is_skipped_and_logged(monkeypatch, tmp_path, caplog):
    import json

    from src.rag import articles

    _write(tmp_path, "one")
    (tmp_path / "glossary.json").write_text(json.dumps({"terms": [
        {"term": "Share", "definition": "Part of a company.", "category": "Stocks", "articles": ["one"]},
        {"term": "Orphan", "definition": "Points nowhere.", "category": "Stocks", "articles": ["gone"]},
    ]}), encoding="utf-8")
    monkeypatch.setattr(articles, "ARTICLES_DIR", tmp_path)
    import src.web_app.knowledge as knowledge

    monkeypatch.setattr(knowledge, "ARTICLES_DIR", tmp_path)
    at = _app()
    section = _glossary(at)
    assert section.label == "Glossary (1 terms)"
    assert [b.label for b in section.button] == ["Read more: One"]
    skipped = [r for r in caplog.records if r.getMessage() == "glossary_term_skipped"]
    assert skipped and "gone" in skipped[0].fields["detail"]


def test_no_glossary_file_leaves_the_section_out(monkeypatch, tmp_path):
    from src.rag import articles

    _write(tmp_path)
    monkeypatch.setattr(articles, "ARTICLES_DIR", tmp_path)
    import src.web_app.knowledge as knowledge

    monkeypatch.setattr(knowledge, "ARTICLES_DIR", tmp_path)
    at = _app()
    assert not any(e.label.startswith("Glossary") for e in _tab(at).expander)


def test_a_source_under_a_chat_answer_opens_its_article():
    """Two answers citing the same article each get their own link, and a news source stays an ordinary link."""
    cite = {"title": "What Is a Bond?", "source": "ClariFi Knowledge Base", "category": "Bonds", "url": None, "kind": "kb",
            "article_id": "what-is-a-bond"}
    news = {"title": "Headline", "source": "reuters.com", "category": None, "url": "https://example.com/a", "kind": "news"}
    unlinked = {**cite, "title": "Glossary: Old term", "article_id": None}      # no article to open: plain text
    turn = {"answer": "A bond is a loan. [1]", "disclaimer": "D.", "agents": [], "results": [], "trace": {}}
    at = _app(chat_history=[
        {"role": "user", "content": "q1", "at": None}, {"role": "assistant", "turn": {**turn, "citations": [cite, news]}, "at": None},
        {"role": "user", "content": "q2", "at": None}, {"role": "assistant", "turn": {**turn, "citations": [cite, unlinked]}, "at": None}])
    assert not at.exception
    assert any(m.value == "2. [Headline](https://example.com/a) — reuters.com" for m in at.markdown)
    assert any(m.value == "2. **Glossary: Old term** — ClariFi Knowledge Base (Bonds)" for m in at.markdown)
    assert at.button(key="source_2_1_1").label == at.button(key="source_1_1_1").label
    at.button(key="source_1_1_1").click().run()
    assert at.session_state["main_tabs"] == KNOWLEDGE_TAB
    assert [s.value for s in _tab(at).subheader] == ["What Is a Bond?"]
