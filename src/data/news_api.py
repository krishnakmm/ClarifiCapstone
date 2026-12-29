"""Financial news search behind a 30-minute cache, with labelled fallbacks.

``search_news(query)`` tries, in order:

1. the unexpired cache                      -> freshness ``cached``
2. Tavily search, news topic  -> ``live``
3. the expired cache                        -> ``fallback``, keeping its original time
4. ``mock_market_data/news_snapshot.json``  -> ``fallback``, provider ``snapshot``: real headlines
                                               captured once by ``build_news_snapshot.py``
5. ``mock_market_data/news.json``           -> ``fallback``, provider ``sample_data``: evergreen
                                               educational pages, never presented as headlines

Only ``http``/``https`` links are kept, and duplicate URLs are removed. Like the market client,
a failed search moves straight on to the next source with no retry. In mock mode
(``Settings.source_mode("news") == "mock"``) only the two offline files are read and no network call is made.
"""
from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypedDict
from urllib.parse import urlsplit, urlunsplit

import requests
import tavily.errors as tavily_errors

from src.core.config import Settings, get_settings
from src.core.logger import log_event
from src.core.state import Freshness
from src.data.cache import TTLCache, register_cache, unregister_cache

SAMPLE_NEWS_PATH = Path(__file__).resolve().parent / "mock_market_data" / "news.json"
NEWS_SNAPSHOT_PATH = SAMPLE_NEWS_PATH.with_name("news_snapshot.json")
MAX_QUERY_CHARS = 400          # Tavily's query limit
MAX_SNIPPET_CHARS = 600        # enough for the LLM; keeps prompts small

# Everything the Tavily client raises for a failed search (it uses requests underneath).
TAVILY_ERRORS: tuple[type[Exception], ...] = (
    tavily_errors.BadRequestError, tavily_errors.ForbiddenError, tavily_errors.InvalidAPIKeyError,
    tavily_errors.MissingAPIKeyError, tavily_errors.TimeoutError, tavily_errors.UsageLimitExceededError,
    requests.RequestException,
)


class NewsItem(TypedDict):
    title: str
    url: str
    source: str              # publisher or site, e.g. "reuters.com"
    published: str | None    # as the provider gives it; None if unknown
    snippet: str


class NewsResult(TypedDict):
    query: str
    items: list[NewsItem]
    fetched_at: str | None   # ISO time ClariFi ran the search; None for sample data
    freshness: Freshness
    cache_status: Literal["hit", "miss", "fallback"]


class NewsUnavailable(Exception):
    """No source could answer (live search failed and the sample file is missing or broken)."""


class _SourceFailed(Exception):
    def __init__(self, reason: str, detail: str | None = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def normalize_query(query: str) -> str:
    """Whitespace collapsed and capped at Tavily's limit. Raises ValueError if empty."""
    cleaned = " ".join((query or "").split())[:MAX_QUERY_CHARS]
    if not cleaned:
        raise ValueError("the news query is empty")
    return cleaned


def cache_key(query: str, max_results: int, days: int | None = None) -> str:
    """Same key for questions that differ only in case, spacing, or trailing punctuation."""
    return f"news:{max_results}:{f'{days}d:' if days else ''}{normalize_query(query).casefold().rstrip('?!. ')}"


def _clean_url(url: Any) -> str | None:
    """The URL without its #fragment, or None unless it's an absolute http(s) link."""
    if not isinstance(url, str):
        return None
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, ""))


def _dedupe_key(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.netloc.removeprefix('www.')}{parts.path.rstrip('/')}?{parts.query}"


def clean_items(raw_items: Any, limit: int) -> list[NewsItem]:
    """Keep only well-formed items with http(s) links, drop duplicate URLs, cap at ``limit``."""
    items: list[NewsItem] = []
    seen: set[str] = set()
    for raw in raw_items if isinstance(raw_items, list) else []:
        if not isinstance(raw, dict):
            continue
        url = _clean_url(raw.get("url"))
        if url is None or _dedupe_key(url) in seen:
            continue
        seen.add(_dedupe_key(url))
        domain = urlsplit(url).netloc.removeprefix("www.")
        title = " ".join(str(raw.get("title") or "").split()) or domain
        snippet = " ".join(str(raw.get("snippet") or raw.get("content") or "").split())
        published = raw.get("published") or raw.get("published_date")
        items.append({
            "title": title[:200],
            "url": url,
            "source": str(raw.get("source") or domain),
            "published": str(published) if published else None,
            "snippet": snippet[:MAX_SNIPPET_CHARS],
        })
        if len(items) >= limit:
            break
    return items


def _tavily_search(api_key: str, query: str, max_results: int, days: int, timeout: float) -> dict:
    from tavily import TavilyClient   # only needed when Tavily is actually used

    # Always pass our key: without one the client goes "keyless" or reads the environment itself.
    return TavilyClient(api_key=api_key).search(
        query, topic="news", days=days, max_results=max_results, search_depth="basic", timeout=timeout,
    )


CACHE_NAME = "News searches"   # the cache's label on the Admin view's dashboard


class NewsClient:
    """News searches with the cache and fallback chain. The app uses one per process
    (:func:`get_news_client`); tests build their own with a fake search and clocks."""

    def __init__(
        self,
        settings: Settings | Callable[[], Settings] = get_settings,
        cache: TTLCache | None = None,
        search_fn: Callable[..., dict] | None = None,
        now: Callable[[], datetime] | None = None,
        sample_path: Path = SAMPLE_NEWS_PATH,
        snapshot_path: Path | None = None,
    ):
        self._settings = settings if callable(settings) else (lambda: settings)
        s = self._settings()
        self.cache = cache if cache is not None else TTLCache(   # "is not None": an empty cache is falsy
            s.news_ttl_minutes * 60, name=CACHE_NAME, max_events=s.cache_max_events)
        self._search = search_fn or _tavily_search
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sample_path = sample_path
        self._snapshot_path = snapshot_path or NEWS_SNAPSHOT_PATH

    @property
    def settings(self) -> Settings:
        return self._settings()

    def search_news(self, query: str, max_results: int | None = None, days: int | None = None) -> NewsResult:
        """``days`` overrides the setting for how old a result may be."""
        s = self.settings
        q = normalize_query(query)
        limit = max_results or s.news_max_results
        if s.source_mode("news") == "mock":
            return self._offline(q, limit, days, reason="mock_mode")

        key = cache_key(q, limit, days)
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.record_outcome("cache")
            return {**cached, "freshness": {**cached["freshness"], "status": "cached"}, "cache_status": "hit"}

        try:
            items = self._tavily(q, limit, days or s.news_days)
        except _SourceFailed as failed:
            log_event("news_source_failed", level="WARNING", provider="tavily", reason=failed.reason,
                      exception=failed.detail)
        else:
            fetched = self._now().isoformat(timespec="seconds")
            result: NewsResult = {
                "query": q, "items": items, "fetched_at": fetched,
                "freshness": {"status": "live", "as_of": fetched, "provider": "tavily"},
                "cache_status": "miss",
            }
            self.cache.set(key, result)
            self.cache.record_outcome("tavily")
            return result

        stale = self.cache.get_stale(key)
        if stale is not None:
            self.cache.record_outcome("expired_cache")
            log_event("news_fallback", level="WARNING", source="expired_cache")
            return {**stale, "freshness": {**stale["freshness"], "status": "fallback"}, "cache_status": "fallback"}
        return self._offline(q, limit, days, reason="provider_failed")

    def _tavily(self, query: str, limit: int, days: int) -> list[NewsItem]:
        s = self.settings
        if not s.key("tavily_api_key"):
            raise _SourceFailed("no_key")
        try:
            payload = self._search(s.key("tavily_api_key"), query, max_results=limit, days=days,
                                   timeout=s.news_timeout_seconds)
        except TAVILY_ERRORS as exc:   # type only: messages could echo request details
            raise _SourceFailed("error", type(exc).__name__) from None
        except ValueError:             # a response that isn't JSON
            raise _SourceFailed("malformed") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise _SourceFailed("malformed")
        return clean_items(payload["results"], limit)

    def _offline(self, query: str, limit: int, days: int | None, reason: str) -> NewsResult:
        """Captured headlines if there are any for this search, else the educational pages.

        ``days`` is given only for a search about one ticker. When such a search wasn't captured, mock mode
        answers honestly with no results: general headlines would look like news about that ticker."""
        snapshot = _load_snapshot(self._snapshot_path)
        if snapshot:
            searches, as_of = snapshot
            items = searches.get(search_key(query))
            if items is None and days is None:
                items = searches.get("general")
            if items is None and reason == "mock_mode":
                items = []
            if items is not None:
                self.cache.record_outcome("sample_mock" if reason == "mock_mode" else "sample_fallback")
                if reason != "mock_mode":
                    log_event("news_fallback", level="WARNING", source="snapshot")
                return {
                    "query": query, "items": clean_items(items, limit), "fetched_at": as_of,
                    "freshness": {"status": "fallback", "as_of": as_of, "provider": "snapshot"},
                    "cache_status": "fallback",
                }
        return self._sample(query, reason)

    def _sample(self, query: str, reason: str) -> NewsResult:
        items, as_of = _load_samples(self._sample_path)
        if not items:
            self.cache.record_outcome("unavailable")
            log_event("news_unavailable", level="WARNING", reason=reason)
            raise NewsUnavailable("No news source is available right now")
        self.cache.record_outcome("sample_mock" if reason == "mock_mode" else "sample_fallback")
        if reason != "mock_mode":
            log_event("news_fallback", level="WARNING", source="sample_data")
        return {
            "query": query, "items": clean_items(items, self.settings.news_max_results), "fetched_at": None,
            "freshness": {"status": "fallback", "as_of": as_of, "provider": "sample_data"},
            "cache_status": "fallback",
        }


def search_key(query: str) -> str:
    """The name a captured search is stored under in the snapshot file."""
    return normalize_query(query).casefold().rstrip("?!. ")


_snapshot_cache: dict[Path, tuple[float, dict[str, list], str]] = {}


def _load_snapshot(path: Path) -> tuple[dict[str, list], str] | None:
    """(captured searches, when they were captured), re-read when the file changes. None without a usable file."""
    try:
        mtime = path.stat().st_mtime
        hit = _snapshot_cache.get(path)
        if not hit or hit[0] != mtime:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data["searches"], dict):
                raise TypeError("searches must be an object")
            hit = _snapshot_cache[path] = (mtime, data["searches"], str(data["as_of"]))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log_event("news_sample_file_error", level="ERROR", path=path.name, exception=type(exc).__name__)
        return None
    return hit[1], hit[2]


_sample_cache: dict[Path, tuple[float, list, str]] = {}


def _load_samples(path: Path) -> tuple[list, str]:
    """(items, as_of) from the sample file, re-read when it changes. Missing or malformed: ([], "")."""
    try:
        mtime = path.stat().st_mtime
        hit = _sample_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1], hit[2]
        data = json.loads(path.read_text(encoding="utf-8"))
        items, as_of = data["items"], str(data.get("as_of") or "")
        if not isinstance(items, list):
            raise TypeError("items must be a list")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log_event("news_sample_file_error", level="ERROR", path=path.name, exception=type(exc).__name__)
        return [], ""
    _sample_cache[path] = (mtime, items, as_of)
    return items, as_of


# --------------------------------------------------------------------------- process-wide client

_client: NewsClient | None = None
_client_lock = threading.Lock()


def get_news_client() -> NewsClient:
    """The one client per process, so every session shares the cache."""
    global _client
    with _client_lock:
        if _client is None:
            _client = NewsClient()
            register_cache(_client.cache)   # the Admin view's cache dashboard reads it from here
        return _client


def reset_news_client() -> None:
    """Drop the shared client (tests, or after changing the cache TTL)."""
    global _client
    with _client_lock:
        _client = None
        unregister_cache(CACHE_NAME)


def search_news(query: str, max_results: int | None = None, days: int | None = None) -> NewsResult:
    """News for ``query`` through the shared client. Raises ``ValueError`` for an empty query and
    ``NewsUnavailable`` if no source can answer."""
    return get_news_client().search_news(query, max_results, days)


# Used by the agent to keep model-written links out of answers (links come only from results).
URL_IN_TEXT = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]*\)|(?:https?://|www\.)\S+", re.I)
