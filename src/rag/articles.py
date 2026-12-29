"""Curated knowledge-base articles: reading, checking and filtering them.

Each article is a Markdown file at ``src/data/knowledge_base/<topic>/<category>/<id>.md`` with a YAML
header. The folders give the grouping and the header repeats it; loading checks that they agree. The
Knowledge tab browses these articles, and ``src/rag/ingest.py`` builds the search index from them.

The glossary is ``src/data/knowledge_base/glossary.json`` (``load_glossary``): short definitions, one search
chunk each. Each term lists the articles that explain it
(``articles``); the first one sets the term's category, and a term's topic follows its category.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

ARTICLES_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"

TOPICS = {"finance-qa": "Finance Q&A", "tax-education": "Tax Education"}   # folder -> name, in display order
TAX_CATEGORIES = ("Retirement Accounts", "Investment Taxes")   # the categories under Tax Education
GLOSSARY_FILE = "glossary.json"

# Sites whose terms or access rules don't allow this use. An article may link to them as further
# reading, but never list them as a reference its content was curated from.
LINK_ONLY_SITES = ("investopedia.com", "bogleheads.org", "finra.org", "openstax.org")

_HEADER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", re.S)
_ID_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class ArticleError(ValueError):
    """An article file that can't be used; the message names the file and the problem."""


@dataclass(frozen=True)
class Link:
    title: str
    publisher: str
    url: str


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    topic: str
    category: str
    subcategory: str
    summary: str
    keywords: tuple[str, ...]
    references: tuple[Link, ...]        # pages the content was curated from
    further_reading: tuple[Link, ...]   # outside links, not used as a source
    last_reviewed: date
    tax_year: int | None
    body: str


@dataclass(frozen=True)
class GlossaryTerm:
    term: str
    definition: str
    category: str
    topic: str
    related: tuple[str, ...]
    articles: tuple[str, ...]           # ids of the articles that explain it; the first sets its category


def topic_of(category: str) -> str:
    """The topic a category belongs to: Tax Education for the tax categories, Finance Q&A for the rest."""
    return TOPICS["tax-education"] if category in TAX_CATEGORIES else TOPICS["finance-qa"]


def folder_name(category: str) -> str:
    """The folder for a category: "ETFs & Mutual Funds" -> "etfs-and-mutual-funds"."""
    return re.sub(r"[^a-z0-9]+", "-", category.lower().replace("&", "and")).strip("-")


def _on_site(url: str, site: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host == site or host.endswith("." + site)


def _text(header: Mapping[str, Any], key: str) -> str:
    value = header.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ArticleError(f"`{key}` must be text")
    return value.strip()


def _links(header: Mapping[str, Any], key: str) -> tuple[Link, ...]:
    raw = header.get(key) or []
    if not isinstance(raw, list) or not all(isinstance(r, dict) for r in raw):
        raise ArticleError(f"`{key}` must be a list of links, each with title, publisher and url")
    links = tuple(Link(_text(r, "title"), _text(r, "publisher"), _text(r, "url")) for r in raw)
    for link in links:
        if not link.url.startswith("https://") or not urlsplit(link.url).hostname:
            raise ArticleError(f"`{key}` has a link that isn't a full https:// address: {link.url}")
    return links


def _parse(path: Path, root: Path, categories: Sequence[str]) -> Article:
    match = _HEADER_RE.match(path.read_text(encoding="utf-8"))
    if not match:
        raise ArticleError("the file must start with a header between two `---` lines")
    header = yaml.safe_load(match.group(1))
    if not isinstance(header, dict):
        raise ArticleError("the header must be a list of `name: value` settings")

    article_id = _text(header, "id")
    if not _ID_RE.fullmatch(article_id) or article_id != path.stem:
        raise ArticleError(f"`id` must match the file name ({path.stem}), in lower case with hyphens")
    topic, category = _text(header, "topic"), _text(header, "category")
    if category not in categories:
        raise ArticleError(f"`category` {category!r} isn't in config.yaml's knowledge_base.categories")
    parts = path.relative_to(root).parts
    if len(parts) != 3 or TOPICS.get(parts[0]) != topic or parts[1] != folder_name(category):
        raise ArticleError(f"the folder doesn't match topic {topic!r} and category {category!r}")

    keywords = header.get("keywords")
    if not isinstance(keywords, list) or not keywords or not all(str(k).strip() for k in keywords):
        raise ArticleError("`keywords` must be a list with at least one keyword")
    references = _links(header, "references")
    if not references:
        raise ArticleError("`references` must name at least one source")
    for ref in references:
        if any(_on_site(ref.url, site) for site in LINK_ONLY_SITES):
            raise ArticleError(f"{ref.url} can only be listed under `further_reading`, not `references`")
    reviewed = header.get("last_reviewed")
    if not isinstance(reviewed, date):
        raise ArticleError("`last_reviewed` must be a date such as 2026-12-19")
    tax_year = header.get("tax_year")
    if tax_year is not None and not isinstance(tax_year, int):
        raise ArticleError("`tax_year` must be a year such as 2026")
    body = match.group(2).strip()
    if not body:
        raise ArticleError("the article has no text")
    return Article(
        id=article_id, title=_text(header, "title"), topic=topic, category=category,
        subcategory=_text(header, "subcategory"), summary=_text(header, "summary"),
        keywords=tuple(str(k).strip() for k in keywords), references=references,
        further_reading=_links(header, "further_reading"), last_reviewed=reviewed, tax_year=tax_year, body=body,
    )


def article_files(root: Path | None = None) -> list[Path]:
    return sorted((root or ARTICLES_DIR).rglob("*.md"))


def load_article(path: Path, categories: Sequence[str], root: Path | None = None) -> Article:
    """One article, or ``ArticleError`` naming the file and what's wrong with it."""
    try:
        return _parse(path, root or ARTICLES_DIR, categories)
    except (ArticleError, yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ArticleError(f"{path.name}: {exc}") from exc


def load_articles(categories: Sequence[str], root: Path | None = None) -> tuple[list[Article], list[str]]:
    """Every usable article, in display order (topic, then config.yaml's category order, then subcategory
    and title), and a message for each file left out. One bad file never hides the others."""
    articles: dict[str, Article] = {}
    problems: list[str] = []
    for path in article_files(root):
        try:
            article = load_article(path, categories, root)
        except ArticleError as exc:
            problems.append(str(exc))
            continue
        if article.id in articles:
            problems.append(f"{path.name}: another article already uses the id {article.id!r}")
            continue
        articles[article.id] = article
    topics = list(TOPICS.values())
    ordered = sorted(articles.values(), key=lambda a: (
        topics.index(a.topic), list(categories).index(a.category), a.subcategory.lower(), a.title.lower()))
    return ordered, problems


def filter_articles(articles: Iterable[Article], text: str = "", topic: str | None = None,
                    categories: Iterable[str] = ()) -> list[Article]:
    """Articles matching every filter that is set. Each word of ``text`` must appear somewhere in the
    article: its title, grouping, summary, keywords or body."""
    words = text.lower().split()
    wanted = set(categories)
    out = []
    for a in articles:
        if (topic and a.topic != topic) or (wanted and a.category not in wanted):
            continue
        haystack = " ".join((a.title, a.topic, a.category, a.subcategory, a.summary, *a.keywords, a.body)).lower()
        if all(w in haystack for w in words):
            out.append(a)
    return out


def load_glossary(categories: Sequence[str], root: Path | None = None,
                  articles: Mapping[str, str] | None = None) -> tuple[list[GlossaryTerm], list[str], list[str]]:
    """(terms in file order, problems, warnings). A problem is an entry that can't be used, or a file that can't
    be read; a warning is a missing file or a ``related`` link to a term that isn't there.

    ``articles`` maps each article id to its category. When given, a term that lists an unknown article, or
    whose category isn't its first article's, is a problem, so the glossary can't drift from the articles."""
    path = (root or ARTICLES_DIR) / GLOSSARY_FILE
    if not path.is_file():
        return [], [], [f"{GLOSSARY_FILE} not found; no glossary terms"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return [], [f"{GLOSSARY_FILE}: not valid JSON ({type(exc).__name__})"], []
    if not isinstance(data, dict) or not isinstance(data.get("terms"), list):
        return [], [f'{GLOSSARY_FILE}: must be an object with a "terms" list'], []
    terms: list[GlossaryTerm] = []
    problems: list[str] = []
    seen: set[str] = set()
    for n, entry in enumerate(data["terms"], start=1):
        where = f"{GLOSSARY_FILE}: term {n}"
        try:
            if not isinstance(entry, dict):
                raise ArticleError("must be an object")
            term, definition, category = (_text(entry, k) for k in ("term", "definition", "category"))
            where = f"{GLOSSARY_FILE}: {term!r}"
            if term.lower() in seen:
                raise ArticleError("appears more than once")
            if category not in categories:
                raise ArticleError(f"category {category!r} isn't in config.yaml's knowledge_base.categories")
            if "http" in definition.lower():
                raise ArticleError("a definition can't hold a link")
            related = entry.get("related", [])
            if not isinstance(related, list) or not all(isinstance(r, str) for r in related):
                raise ArticleError("`related` must be a list of term names")
            ids = entry.get("articles")
            if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i.strip() for i in ids):
                raise ArticleError("`articles` must list the ids of the articles that explain it")
            if articles is not None:
                unknown = [i for i in ids if i not in articles]
                if unknown:
                    raise ArticleError(f"lists unknown article(s): {', '.join(unknown)}")
                if articles[ids[0]] != category:
                    raise ArticleError(f"category {category!r} isn't its first article's ({articles[ids[0]]!r})")
        except ArticleError as exc:
            problems.append(f"{where} {exc}")
            continue
        seen.add(term.lower())
        terms.append(GlossaryTerm(term, definition, category, topic_of(category), tuple(related), tuple(ids)))
    warnings = [f"{GLOSSARY_FILE}: {t.term!r} links to unknown term {r!r}"
                for t in terms for r in t.related if r.lower() not in seen]
    return terms, problems, warnings


def filter_glossary(terms: Iterable[GlossaryTerm], text: str = "", topic: str | None = None,
                    categories: Iterable[str] = ()) -> list[GlossaryTerm]:
    """Terms matching every filter that is set; each word of ``text`` must appear in the term or its definition."""
    words = text.lower().split()
    wanted = set(categories)
    return [t for t in terms
            if not (topic and t.topic != topic) and not (wanted and t.category not in wanted)
            and all(w in f"{t.term} {t.definition}".lower() for w in words)]
