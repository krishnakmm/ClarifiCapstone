"""The Knowledge tab: browse, filter and read the curated articles and the glossary. No LLM."""
from __future__ import annotations

import re
from itertools import groupby

import streamlit as st

from src.core.config import get_settings
from src.core.disclaimers import GENERAL_DISCLAIMER, TAX_DISCLAIMER
from src.core.logger import log_event
from src.rag.articles import (ARTICLES_DIR, GLOSSARY_FILE, TOPICS, Article, GlossaryTerm, Link, article_files,
                               filter_articles, filter_glossary, load_articles, load_glossary)
from src.web_app import illustrations as art
from src.web_app.components import (CHAT_TAB, KNOWLEDGE_OPEN_KEY as OPEN_KEY, KNOWLEDGE_TAB, TABS_KEY, render_ask_in_chat, render_disclaimer,
                                     render_tab_note)

SEARCH_KEY, TOPIC_KEY, CATEGORY_KEY = "knowledge_search_input", "knowledge_topic", "knowledge_categories"
ALL_TOPICS = "All topics"
CHAT_NOTE = "Have a question, or want something explained further? Ask in your own words on the"
TOPIC_ICONS = {"Finance Q&A": ":material/school:", "Tax Education": ":material/receipt_long:"}


def article_chat_question(title: str) -> str:
    """The question the article's "Ask in Chat" link fills in."""
    return f"Can you explain this in simple terms, with an example: {title}"


def _fingerprint() -> tuple[int, float]:
    """Changes when an article is added, removed or edited, so the cached articles are read again."""
    files = article_files()
    return len(files), max((f.stat().st_mtime for f in files), default=0.0)


@st.cache_resource(show_spinner=False, max_entries=1)
def _read_articles(fingerprint: tuple[int, float], categories: tuple[str, ...]) -> list[Article]:
    articles, problems = load_articles(categories)
    for problem in problems:
        log_event("article_skipped", level="WARNING", error="article_invalid", detail=problem)
    return articles


def _glossary_fingerprint() -> tuple[float, tuple[int, float]]:
    """Changes when the glossary or an article changes, since each term is checked against the articles."""
    path = ARTICLES_DIR / GLOSSARY_FILE
    return (path.stat().st_mtime if path.is_file() else 0.0), _fingerprint()


@st.cache_resource(show_spinner=False, max_entries=1)
def _read_glossary(fingerprint: tuple[float, tuple[int, float]], categories: tuple[str, ...]) -> list[GlossaryTerm]:
    """The glossary, checked against the articles: a term listing an unknown article is skipped and logged."""
    articles = _read_articles(fingerprint[1], categories)
    terms, problems, _ = load_glossary(categories, articles={a.id: a.category for a in articles})
    for problem in problems:
        log_event("glossary_term_skipped", level="WARNING", error="glossary_invalid", detail=problem)
    return terms


def _plain_dollars(markdown: str) -> str:
    """Streamlit reads $...$ as a formula, so dollar signs are escaped to show as money."""
    return re.sub(r"(?<!\\)\$", r"\\$", markdown)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _open(article_id: str) -> None:
    st.session_state[OPEN_KEY] = article_id


def _close() -> None:
    st.session_state.pop(OPEN_KEY, None)


def _clear_filters() -> None:
    for key in (SEARCH_KEY, TOPIC_KEY, CATEGORY_KEY):
        st.session_state.pop(key, None)


def render_knowledge_tab() -> None:
    articles = _read_articles(_fingerprint(), get_settings().kb_categories)
    opened = next((a for a in articles if a.id == st.session_state.get(OPEN_KEY)), None)
    if opened:
        for key in (SEARCH_KEY, TOPIC_KEY, CATEGORY_KEY):   # keep the filters while their widgets are hidden
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
        _render_article(opened)
    else:
        _render_list(articles)


def _render_list(articles: list[Article]) -> None:
    art.render_tab_header("knowledge")
    if not articles:
        st.info("No articles are available yet.", icon=":material/info:")
        render_disclaimer(GENERAL_DISCLAIMER)
        return

    render_tab_note(CHAT_NOTE, ":material/forum:", "Chat tab", CHAT_TAB, key="to_chat", label="Search articles")
    text = st.text_input("Search articles", placeholder="Try ETF, budget or Roth", key=SEARCH_KEY,
                         icon=":material/search:", label_visibility="collapsed")   # the label is in the row above
    choice = st.segmented_control("Topic", [ALL_TOPICS, *TOPICS.values()], default=ALL_TOPICS, key=TOPIC_KEY)
    topic = choice if choice in TOPICS.values() else None
    available = list(dict.fromkeys(a.category for a in articles if not topic or a.topic == topic))
    if CATEGORY_KEY in st.session_state:    # a category of the other topic is no longer an option
        st.session_state[CATEGORY_KEY] = [c for c in st.session_state[CATEGORY_KEY] if c in available]
    categories = st.pills("Categories", available, selection_mode="multi", key=CATEGORY_KEY)

    if st.session_state.get(TABS_KEY) != KNOWLEDGE_TAB:
        # Streamlit redraws every tab on every click. The list is about a thousand elements that hold no state, so
        # it's drawn only while this tab is open; the filters above always are, or Streamlit would forget them.
        return

    matches = filter_articles(articles, text, topic, categories)
    filtered = bool(text.strip() or topic or categories)
    count, clear = st.columns([4, 1], vertical_alignment="center")
    with count:
        st.caption(f"Showing {len(matches)} of {len(articles)} articles")
    with clear:
        if filtered:
            st.button("Clear filters", key="knowledge_clear", on_click=_clear_filters, width="stretch")

    if not matches:
        st.info("No articles match these filters. Try another word, or clear the filters.", icon=":material/info:")
    for topic_name, in_topic in groupby(matches, key=lambda a: a.topic):
        st.markdown(f"#### {TOPIC_ICONS[topic_name]} {topic_name}")
        for category, in_category in groupby(in_topic, key=lambda a: a.category):
            group = list(in_category)
            with st.expander(f"{category} ({len(group)})", expanded=filtered):
                for subcategory, rows in groupby(group, key=lambda a: a.subcategory):
                    st.markdown(f"**{subcategory}**")
                    for article in rows:
                        st.button(article.title, key=f"knowledge_article_{article.id}", type="tertiary",
                                  icon=":material/article:", on_click=_open, args=(article.id,))
                        st.caption(_plain_dollars(article.summary))
    _render_glossary(text, topic, categories, filtered, {a.id: a.title for a in articles})
    render_disclaimer(GENERAL_DISCLAIMER)


def _render_glossary(text: str, topic: str | None, categories: list[str], filtered: bool,
                     titles: dict[str, str]) -> None:
    """The glossary terms matching the same filters as the articles, in one section. Each term links to the
    articles that explain it."""
    glossary = _read_glossary(_glossary_fingerprint(), get_settings().kb_categories)
    if not glossary:
        return
    terms = filter_glossary(glossary, text, topic, categories)
    label = f"Glossary ({len(terms)} of {len(glossary)} terms)" if filtered else f"Glossary ({len(glossary)} terms)"
    with st.expander(label, icon=":material/menu_book:", expanded=filtered and bool(terms)):
        if not terms:
            st.caption("No glossary terms match these filters.")
        for term in sorted(terms, key=lambda t: t.term.lower()):
            st.markdown(f"**{term.term}**: {_plain_dollars(term.definition)}")
            if term.related:
                st.caption("Related: " + ", ".join(term.related))
            for article_id in (i for i in term.articles if i in titles):
                st.button(f"Read more: {titles[article_id]}", key=f"knowledge_glossary_{_slug(term.term)}_{article_id}",
                          type="tertiary", icon=":material/article:", on_click=_open, args=(article_id,))


def _link_list(links: tuple[Link, ...]) -> str:
    return "\n".join(f"- [{link.title}]({link.url}) — {link.publisher}" for link in links)


def _render_article(article: Article) -> None:
    st.button("Back to all articles", icon=":material/arrow_back:", key="knowledge_back", on_click=_close)
    st.caption(f"{article.topic} › {article.category} › {article.subcategory}")
    st.subheader(article.title)
    st.markdown(f"*{_plain_dollars(article.summary)}*")
    st.markdown(_plain_dollars(re.sub(r"^## ", "#### ", article.body, flags=re.M)))

    st.divider()
    st.markdown("**Keywords:** " + ", ".join(article.keywords))
    st.markdown("**References**\n\n" + _link_list(article.references))
    if article.further_reading:
        st.markdown("**Further reading**\n\n" + _link_list(article.further_reading))
        st.caption("Further reading links go to outside sites. This article wasn't based on them.")
    reviewed = f"Last reviewed {article.last_reviewed:%B} {article.last_reviewed.day}, {article.last_reviewed.year}"
    st.caption(reviewed + (f" · Figures are for tax year {article.tax_year}" if article.tax_year else ""))
    render_ask_in_chat("Ask about this article in Chat", article_chat_question(article.title), key="article")
    render_disclaimer(TAX_DISCLAIMER if article.topic == "Tax Education" else GENERAL_DISCLAIMER)
