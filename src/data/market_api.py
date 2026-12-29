"""Stock and ETF quotes behind a 30-minute cache, with labelled fallbacks.

``get_quote(symbol)`` tries, in order:

1. the unexpired cache                       -> freshness ``cached``
2. Alpha Vantage ``GLOBAL_QUOTE``            -> ``live``
3. yfinance                                  -> ``live``
4. the expired cache                         -> ``fallback``, keeping its original time
5. ``mock_market_data/quotes.json``          -> ``fallback``, provider ``snapshot`` (real closes from
                                               ``build_quote_snapshot.py``) or ``sample_data``
6. none of these                             -> raises ``QuoteUnavailable``

There's no backoff-and-retry: at 5 calls a minute a retry could stall a chat answer for a minute,
so a failed source moves straight on to the next one, and the answer says where its figures came
from. A local counter keeps Alpha Vantage inside its free-tier limits.

``get_history(symbol)`` returns up to a year of daily closes the same way, except that
yfinance comes first, to save Alpha Vantage's 25 calls a day for quotes, and the offline file is
``mock_market_data/history.json``.

``get_fundamentals(symbol)`` returns the sector (or a fund's category), P/E, dividend yield and 52-week range,
each ``None`` when unknown, with the same cache and fallbacks, yfinance first. Offline it reads
``mock_market_data/fundamentals.json`` and works the 52-week range out from the history file when that has none.

In mock mode (``Settings.source_mode("market") == "mock"``) only the sample file is read and no
network call is made. An unknown symbol is reported as not found and never answered with
sample data.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypedDict

import requests

from src.core.config import Settings, get_settings
from src.core.logger import log_event
from src.core.state import Freshness
from src.data.cache import TTLCache, register_cache, unregister_cache

SYMBOL_RE = re.compile(r"^[A-Z0-9.\-]{1,10}$")
ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"
# The offline quotes file. Read when a client is created, so tests can point it at their own fixed file.
SAMPLE_QUOTES_PATH = Path(__file__).resolve().parent / "mock_market_data" / "quotes.json"
SAMPLE_HISTORY_PATH = SAMPLE_QUOTES_PATH.with_name("history.json")   # daily closes, same rules
SAMPLE_FUNDAMENTALS_PATH = SAMPLE_QUOTES_PATH.with_name("fundamentals.json")
# Alpha Vantage's free daily prices aren't adjusted for stock splits, so a one-day move beyond these
# ratios is taken for a split and the history is refused, not drawn as a crash.
SPLIT_RATIOS = (0.6, 1.7)


class Quote(TypedDict):
    symbol: str
    price: float
    change: float            # since the previous close
    change_pct: float        # percent, e.g. 1.25 means +1.25%
    volume: int | None
    trading_day: str         # YYYY-MM-DD: the day the price is from (free-tier quotes can be end-of-day)
    fetched_at: str | None   # ISO time ClariFi got it from the provider; None for sample data
    freshness: Freshness
    cache_status: Literal["hit", "miss", "fallback"]


class History(TypedDict):
    symbol: str
    days: list[str]          # YYYY-MM-DD, oldest first
    closes: list[float]      # adjusted for splits, not for dividends
    fetched_at: str | None
    freshness: Freshness
    cache_status: Literal["hit", "miss", "fallback"]


class Fundamentals(TypedDict):
    symbol: str
    name: str | None
    sector: str | None             # a company's sector
    category: str | None           # a fund's category, e.g. "Large Blend"
    pe_ratio: float | None         # trailing price-to-earnings; None when there are no earnings
    dividend_yield_pct: float | None   # percent, e.g. 0.41 means 0.41%; 0.0 for a company that pays none
    week52_low: float | None
    week52_high: float | None
    range_from_closes: bool        # the 52-week range was worked out from daily closes, not given by the provider
    fetched_at: str | None
    freshness: Freshness
    cache_status: Literal["hit", "miss", "fallback"]


FUNDAMENTAL_FIELDS = ("name", "sector", "category", "pe_ratio", "dividend_yield_pct", "week52_low", "week52_high")


class MarketDataError(Exception):
    """Base class for the errors ``get_quote`` and ``get_history`` raise. ``symbol`` is the symbol asked about."""

    def __init__(self, symbol: str, message: str):
        super().__init__(message)
        self.symbol = symbol


class InvalidSymbol(MarketDataError, ValueError):
    """The text isn't a ticker symbol (letters, digits, '.' or '-', at most 10)."""


class SymbolNotFound(MarketDataError):
    """Every quote provider answered, and none has data for this symbol."""


class QuoteUnavailable(MarketDataError):
    """No source could give a quote for a symbol that may well exist."""


class HistoryUnavailable(MarketDataError):
    """No source could give past prices for this symbol."""


class FundamentalsUnavailable(MarketDataError):
    """No source knows anything about this symbol's fundamentals."""


class _SourceFailed(Exception):
    """One source couldn't answer; the client moves on to the next. ``reason`` is a short code."""

    def __init__(self, reason: str, detail: str | None = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def normalize_symbol(symbol: str) -> str:
    """Upper-case, strip spaces and a leading ``$``, and validate. Raises ``InvalidSymbol``."""
    cleaned = (symbol or "").strip().lstrip("$").strip().upper()
    if not SYMBOL_RE.fullmatch(cleaned):
        raise InvalidSymbol(cleaned or str(symbol), f"{symbol!r} isn't a valid ticker symbol")
    return cleaned


# --------------------------------------------------------------------------- Alpha Vantage limits


class RateLimiter:
    """Local counter for Alpha Vantage's free tier: ``per_minute`` calls in any 60 s, ``per_day``
    calls per UTC day. Thread-safe; ``clock`` returns epoch seconds and is injectable."""

    def __init__(self, per_minute: int, per_day: int, clock: Callable[[], float] = time.time):
        self.per_minute = per_minute
        self.per_day = per_day
        self._clock = clock
        self._recent: deque[float] = deque()
        self._day: date | None = None
        self._day_count = 0
        self._blocked_until = 0.0
        self._lock = threading.Lock()

    def _roll_day(self, now: float) -> None:
        today = datetime.fromtimestamp(now, timezone.utc).date()
        if today != self._day:
            self._day, self._day_count = today, 0

    def try_acquire(self) -> bool:
        """Count one call and return True, or return False if a limit is reached."""
        now = self._clock()
        with self._lock:
            if now < self._blocked_until:
                return False
            self._roll_day(now)
            if self._day_count >= self.per_day:
                return False
            while self._recent and now - self._recent[0] >= 60:
                self._recent.popleft()
            if len(self._recent) >= self.per_minute:
                return False
            self._recent.append(now)
            self._day_count += 1
            return True

    def block_minute(self) -> None:
        """The provider said the per-minute limit is hit: stop for 60 s."""
        with self._lock:
            self._blocked_until = self._clock() + 60

    def block_day(self) -> None:
        """The provider said the daily limit is hit: stop until the next UTC day."""
        now = self._clock()
        with self._lock:
            self._roll_day(now)
            self._day_count = self.per_day

    @property
    def used_today(self) -> int:
        with self._lock:
            self._roll_day(self._clock())
            return self._day_count


# --------------------------------------------------------------------------- providers


def _fetch_yfinance(symbol: str, timeout: float) -> dict | None:
    """Latest daily close from yfinance, or None if it has no data for the symbol."""
    import yfinance as yf   # slow import; only needed when this source is actually used

    hist = yf.Ticker(symbol.replace(".", "-")).history(period="5d", interval="1d", auto_adjust=False, timeout=timeout)
    if hist is None or hist.empty or "Close" not in hist:
        return None
    closes = hist["Close"].dropna()
    if len(closes) < 2:
        return None
    last, prev = float(closes.iloc[-1]), float(closes.iloc[-2])
    volume = hist["Volume"].loc[closes.index[-1]] if "Volume" in hist else None
    return {
        "price": last,
        "change": last - prev,
        "change_pct": (last - prev) / prev * 100 if prev else 0.0,
        "volume": None if volume is None or volume != volume else int(volume),   # NaN check
        "trading_day": closes.index[-1].date().isoformat(),
    }


def _fetch_yfinance_history(symbol: str, timeout: float) -> list[tuple[str, float]] | None:
    """A year of daily closes from yfinance, adjusted for splits, or None if it has no data."""
    import yfinance as yf

    hist = yf.Ticker(symbol.replace(".", "-")).history(period="1y", interval="1d", auto_adjust=False, timeout=timeout)
    if hist is None or hist.empty or "Close" not in hist:
        return None
    return [(day.date().isoformat(), float(close)) for day, close in hist["Close"].dropna().items()]


def _fetch_yfinance_fundamentals(symbol: str, timeout: float) -> dict | None:
    """Sector, P/E, dividend yield and 52-week range from yfinance, or None if it knows nothing."""
    import yfinance as yf

    info = yf.Ticker(symbol.replace(".", "-")).info or {}
    raw = {
        "name": info.get("shortName") or info.get("longName"),
        "sector": info.get("sector"),
        "category": info.get("category"),
        "pe_ratio": info.get("trailingPE"),
        "dividend_yield_pct": info.get("dividendYield"),   # yfinance gives this in percent
        "week52_low": info.get("fiftyTwoWeekLow"),
        "week52_high": info.get("fiftyTwoWeekHigh"),
    }
    return raw if any(raw[k] is not None for k in FUNDAMENTAL_FIELDS[1:]) else None


def _positive(value: Any) -> float | None:
    """A usable positive number, or None for a missing, zero, negative or non-numeric value ("None", "-")."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 4) if 0 < number < float("inf") else None


def _check_fundamentals(raw: dict) -> dict:
    """Clean a provider's fundamentals: unknown values become None, never zero (a zero dividend yield stays,
    as it means the company pays none). A range whose low is above its high is dropped."""
    def text(key: str) -> str | None:
        value = raw.get(key)
        return value.strip() if isinstance(value, str) and value.strip() and value.strip().lower() not in ("none", "-") else None

    dividend = raw.get("dividend_yield_pct")
    try:
        dividend = round(float(dividend), 4) if dividend is not None and 0 <= float(dividend) < 100 else None
    except (TypeError, ValueError):
        dividend = None
    low, high = _positive(raw.get("week52_low")), _positive(raw.get("week52_high"))
    if low is None or high is None or low > high:
        low = high = None
    figures = {"name": text("name"), "sector": text("sector"), "category": text("category"),
               "pe_ratio": _positive(raw.get("pe_ratio")), "dividend_yield_pct": dividend,
               "week52_low": low, "week52_high": high}
    if all(figures[k] is None for k in FUNDAMENTAL_FIELDS[1:]):
        raise _SourceFailed("no_data")
    return figures


def _check_history(rows: Any) -> dict:
    """``{"days", "closes"}`` from (day, close) rows, oldest first, or ``_SourceFailed('malformed')``."""
    try:
        checked = sorted((date.fromisoformat(str(day)).isoformat(), round(float(close), 4)) for day, close in rows)
    except (TypeError, ValueError):
        raise _SourceFailed("malformed") from None
    if len(checked) < 2 or any(not 0 < close < float("inf") for _, close in checked):
        raise _SourceFailed("malformed")
    return {"days": [d for d, _ in checked], "closes": [c for _, c in checked]}


def _check_figures(raw: Any) -> dict:
    """Validate a provider's figures; raise ``_SourceFailed('malformed')`` if any is unusable."""
    try:
        price = float(raw["price"])
        change = float(raw["change"])
        change_pct = float(raw["change_pct"])
        volume = None if raw.get("volume") is None else int(raw["volume"])
        trading_day = date.fromisoformat(str(raw["trading_day"])).isoformat()
    except (KeyError, TypeError, ValueError, AttributeError):
        raise _SourceFailed("malformed") from None
    if price <= 0 or price != price or change != change or change_pct != change_pct:
        raise _SourceFailed("malformed")
    return {"price": price, "change": change, "change_pct": change_pct, "volume": volume,
            "trading_day": trading_day}


CACHE_NAME = "Market quotes"   # the cache's label on the Admin view's dashboard


class MarketClient:
    """Quote lookups with the cache and fallback chain. The app uses one per process
    (:func:`get_market_client`); tests build their own with fakes for the HTTP call, yfinance,
    and the clocks."""

    def __init__(
        self,
        settings: Settings | Callable[[], Settings] = get_settings,
        cache: TTLCache | None = None,
        limiter: RateLimiter | None = None,
        http_get: Callable[..., Any] | None = None,
        yf_fetch: Callable[[str, float], dict | None] | None = None,
        now: Callable[[], datetime] | None = None,
        sample_path: Path | None = None,
        yf_history: Callable[[str, float], list[tuple[str, float]] | None] | None = None,
        history_path: Path | None = None,
        yf_fundamentals: Callable[[str, float], dict | None] | None = None,
        fundamentals_path: Path | None = None,
    ):
        self._settings = settings if callable(settings) else (lambda: settings)
        s = self._settings()
        # "is not None": an empty TTLCache is falsy (it has __len__).
        self.cache = cache if cache is not None else TTLCache(
            s.market_data_ttl_minutes * 60, name=CACHE_NAME, max_events=s.cache_max_events)
        self.limiter = limiter if limiter is not None else RateLimiter(s.alpha_vantage_per_minute, s.alpha_vantage_per_day)
        self._http_get = http_get or requests.get
        self._yf_fetch = yf_fetch or _fetch_yfinance
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sample_path = sample_path or SAMPLE_QUOTES_PATH
        self._yf_history = yf_history or _fetch_yfinance_history
        self._history_path = history_path or SAMPLE_HISTORY_PATH
        self._yf_fundamentals = yf_fundamentals or _fetch_yfinance_fundamentals
        self._fundamentals_path = fundamentals_path or SAMPLE_FUNDAMENTALS_PATH

    @property
    def settings(self) -> Settings:
        return self._settings()

    # ---- public ---------------------------------------------------------------
    def get_quote(self, symbol: str, *, holding: bool = False) -> Quote:
        """The latest quote. ``holding`` is for refreshing a user's portfolio: the symbol stays out of the logs."""
        sym = normalize_symbol(symbol)
        logged = "(holding)" if holding else sym
        if self.settings.source_mode("market") == "mock":
            return self._sample(sym, reason="mock_mode", logged=logged)

        key = f"quote:{sym}"
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.record_outcome("cache")
            return {**cached, "freshness": {**cached["freshness"], "status": "cached"}, "cache_status": "hit"}

        reasons = []
        for provider, fetch in (("alpha_vantage", self._alpha_vantage), ("yfinance", self._yfinance)):
            try:
                figures = fetch(sym)
            except _SourceFailed as failed:
                reasons.append(failed.reason)
                log_event("market_source_failed", level="WARNING", provider=provider, symbol=logged,
                          reason=failed.reason, exception=failed.detail)
                continue
            quote: Quote = {
                "symbol": sym, **figures,
                "fetched_at": self._now().isoformat(timespec="seconds"),
                "freshness": {"status": "live", "as_of": figures["trading_day"], "provider": provider},
                "cache_status": "miss",
            }
            self.cache.set(key, quote)
            self.cache.record_outcome(provider)
            return quote

        stale = self.cache.get_stale(key)
        if stale is not None:
            self.cache.record_outcome("expired_cache")
            log_event("market_fallback", level="WARNING", symbol=logged, source="expired_cache")
            return {**stale, "freshness": {**stale["freshness"], "status": "fallback"}, "cache_status": "fallback"}
        if all(reason == "no_data" for reason in reasons):   # both answered, so sample data would hide a wrong ticker
            raise SymbolNotFound(sym, f"No quote found for {sym}")
        return self._sample(sym, reason="providers_failed", logged=logged)

    def get_history(self, symbol: str, *, holding: bool = False) -> History:
        """Up to a year of daily closes. Raises ``InvalidSymbol`` or ``HistoryUnavailable``.

        ``holding`` is for a lookup of everything in a user's portfolio: the symbol stays out of the
        logs, and Alpha Vantage is skipped so one update can't use up its 25 calls a day."""
        sym = normalize_symbol(symbol)
        logged = "(holding)" if holding else sym
        if self.settings.source_mode("market") == "mock":
            return self._sample_history(sym, reason="mock_mode", logged=logged)

        key = f"history:{sym}"
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.record_outcome("cache")
            return {**cached, "freshness": {**cached["freshness"], "status": "cached"}, "cache_status": "hit"}

        sources = (("yfinance", self._yfinance_history), ("alpha_vantage", self._alpha_vantage_history))
        for provider, fetch in sources[:1] if holding else sources:
            try:
                prices = fetch(sym)
            except _SourceFailed as failed:
                log_event("market_source_failed", level="WARNING", provider=provider, symbol=logged, data="history",
                          reason=failed.reason, exception=failed.detail)
                continue
            history: History = {
                "symbol": sym, **prices,
                "fetched_at": self._now().isoformat(timespec="seconds"),
                "freshness": {"status": "live", "as_of": prices["days"][-1], "provider": provider},
                "cache_status": "miss",
            }
            self.cache.set(key, history)
            self.cache.record_outcome(provider)
            return history

        stale = self.cache.get_stale(key)
        if stale is not None:
            self.cache.record_outcome("expired_cache")
            log_event("market_fallback", level="WARNING", symbol=logged, source="expired_cache", data="history")
            return {**stale, "freshness": {**stale["freshness"], "status": "fallback"}, "cache_status": "fallback"}
        return self._sample_history(sym, reason="providers_failed", logged=logged)

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        """Sector, P/E, dividend yield and 52-week range, each None when unknown. Raises ``InvalidSymbol`` or
        ``FundamentalsUnavailable``. yfinance comes first, to save Alpha Vantage's 25 calls a day for quotes."""
        sym = normalize_symbol(symbol)
        if self.settings.source_mode("market") == "mock":
            return self._sample_fundamentals(sym, reason="mock_mode")

        key = f"fundamentals:{sym}"
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.record_outcome("cache")
            return {**cached, "freshness": {**cached["freshness"], "status": "cached"}, "cache_status": "hit"}

        for provider, fetch in (("yfinance", self._yfinance_fundamentals), ("alpha_vantage", self._alpha_vantage_fundamentals)):
            try:
                figures = fetch(sym)
            except _SourceFailed as failed:
                log_event("market_source_failed", level="WARNING", provider=provider, symbol=sym, data="fundamentals",
                          reason=failed.reason, exception=failed.detail)
                continue
            now = self._now()
            found: Fundamentals = {
                "symbol": sym, **figures, "range_from_closes": False,   # type: ignore[typeddict-item]
                "fetched_at": now.isoformat(timespec="seconds"),
                "freshness": {"status": "live", "as_of": now.date().isoformat(), "provider": provider},
                "cache_status": "miss",
            }
            self.cache.set(key, found)
            self.cache.record_outcome(provider)
            return found

        stale = self.cache.get_stale(key)
        if stale is not None:
            self.cache.record_outcome("expired_cache")
            log_event("market_fallback", level="WARNING", symbol=sym, source="expired_cache", data="fundamentals")
            return {**stale, "freshness": {**stale["freshness"], "status": "fallback"}, "cache_status": "fallback"}
        return self._sample_fundamentals(sym, reason="providers_failed")

    # ---- sources --------------------------------------------------------------
    def _yfinance_fundamentals(self, sym: str) -> dict:
        try:
            raw = self._yf_fundamentals(sym, self.settings.market_timeout_seconds)
        except Exception as exc:   # as for quotes: yfinance can fail in any way  # noqa: BLE001
            raise _SourceFailed("error", type(exc).__name__) from None
        if not raw:
            raise _SourceFailed("no_data")
        return _check_fundamentals(raw)

    def _alpha_vantage_fundamentals(self, sym: str) -> dict:
        """Alpha Vantage's company overview. It covers companies only: a fund comes back empty."""
        payload = self._alpha_vantage_payload(sym, "OVERVIEW")
        if not payload.get("Symbol"):
            raise _SourceFailed("no_data")
        dividend = _positive(payload.get("DividendYield"))
        if dividend is None and str(payload.get("DividendYield", "")).strip() in ("0", "0.0", "0.00"):
            dividend = 0.0
        sector = payload.get("Sector")
        return _check_fundamentals({
            "name": payload.get("Name"),
            "sector": sector.title() if isinstance(sector, str) and sector.isupper() else sector,
            "pe_ratio": payload.get("PERatio"),
            "dividend_yield_pct": None if dividend is None else dividend * 100,   # Alpha Vantage gives a fraction
            "week52_low": payload.get("52WeekLow"),
            "week52_high": payload.get("52WeekHigh"),
        })

    def _sample_fundamentals(self, sym: str, reason: str) -> Fundamentals:
        """From the offline file; the 52-week range is worked out from the history file when the entry has none."""
        entries, provider = _load_sample_fundamentals(self._fundamentals_path)
        try:
            figures = _check_fundamentals(entries.get(sym) or {})
        except _SourceFailed:
            figures = dict.fromkeys(FUNDAMENTAL_FIELDS)
        figures["name"] = figures["name"] or security_name(sym, self._sample_path)
        from_closes = False
        if figures["week52_low"] is None:
            days, closes, history_provider = _load_sample_history(self._history_path)
            year = [c for c in (closes.get(sym) or [])[-252:] if c]   # about 252 trading days in a year
            if len(year) >= 2:
                figures["week52_low"], figures["week52_high"] = min(year), max(year)
                from_closes = True
                provider = provider if entries.get(sym) else history_provider
        if all(figures[k] is None for k in FUNDAMENTAL_FIELDS[1:]):
            self.cache.record_outcome("unavailable")
            log_event("market_fundamentals_unavailable", level="WARNING", symbol=sym, reason=reason)
            raise FundamentalsUnavailable(sym, f"No fundamentals are available for {sym} right now")
        self.cache.record_outcome("sample_mock" if reason == "mock_mode" else "sample_fallback")
        if reason != "mock_mode":
            log_event("market_fallback", level="WARNING", symbol=sym, source=provider, data="fundamentals")
        as_of = _load_sample_history(self._history_path)[0][-1:] or [None]
        return {"symbol": sym, **figures, "range_from_closes": from_closes, "fetched_at": None,   # type: ignore[typeddict-item]
                "freshness": {"status": "fallback", "as_of": as_of[0], "provider": provider}, "cache_status": "fallback"}

    def _alpha_vantage_payload(self, sym: str, function: str) -> dict:
        """One Alpha Vantage answer, counted against the free-tier limits."""
        s = self.settings
        if not s.key("alpha_vantage_api_key"):
            raise _SourceFailed("no_key")
        if not self.limiter.try_acquire():
            raise _SourceFailed("local_limit")
        try:
            resp = self._http_get(
                ALPHA_VANTAGE_URL,
                params={"function": function, "symbol": sym, "apikey": s.key("alpha_vantage_api_key")},
                timeout=s.market_timeout_seconds,
            )
        except requests.RequestException as exc:   # never log the URL: it carries the key
            raise _SourceFailed("http_error", type(exc).__name__) from None
        if getattr(resp, "status_code", None) != 200:
            raise _SourceFailed(f"http_{getattr(resp, 'status_code', 'unknown')}")
        try:
            payload = resp.json()
        except ValueError:
            raise _SourceFailed("malformed") from None
        if not isinstance(payload, dict):
            raise _SourceFailed("malformed")

        # Rate limits come back as HTTP 200 with a Note or Information field.
        notice = payload.get("Note") or payload.get("Information")
        if notice:
            if re.search(r"per day|daily", str(notice), re.I):
                self.limiter.block_day()
            else:
                self.limiter.block_minute()
            raise _SourceFailed("rate_limited")
        if "Error Message" in payload:
            raise _SourceFailed("api_error")
        return payload

    def _alpha_vantage(self, sym: str) -> dict:
        payload = self._alpha_vantage_payload(sym, "GLOBAL_QUOTE")
        quote = payload.get("Global Quote")
        if not isinstance(quote, dict):
            raise _SourceFailed("malformed")
        if not quote:   # an unknown symbol comes back as an empty Global Quote
            raise _SourceFailed("no_data")
        try:
            raw = {
                "price": quote["05. price"],
                "change": quote["09. change"],
                "change_pct": str(quote["10. change percent"]).rstrip("%"),
                "volume": quote.get("06. volume"),
                "trading_day": quote["07. latest trading day"],
            }
        except KeyError:
            raise _SourceFailed("malformed") from None
        return _check_figures(raw)

    def _alpha_vantage_history(self, sym: str) -> dict:
        """The free tier's daily prices: the last 100 trading days, about five months."""
        series = self._alpha_vantage_payload(sym, "TIME_SERIES_DAILY").get("Time Series (Daily)")
        if not isinstance(series, dict):
            raise _SourceFailed("malformed")
        try:
            prices = _check_history([(day, row["4. close"]) for day, row in series.items()])
        except (KeyError, TypeError):
            raise _SourceFailed("malformed") from None
        low, high = SPLIT_RATIOS
        if any(not low < b / a < high for a, b in zip(prices["closes"], prices["closes"][1:])):
            raise _SourceFailed("possible_split")
        return prices

    def _yfinance_history(self, sym: str) -> dict:
        try:
            rows = self._yf_history(sym, self.settings.market_timeout_seconds)
        except Exception as exc:   # as for quotes: yfinance can fail in any way  # noqa: BLE001
            raise _SourceFailed("error", type(exc).__name__) from None
        if not rows:
            raise _SourceFailed("no_data")
        return _check_history(rows)

    def _sample_history(self, sym: str, reason: str, logged: str) -> History:
        days, closes, provider = _load_sample_history(self._history_path)
        try:
            prices = _check_history([(d, c) for d, c in zip(days, closes.get(sym) or []) if c is not None])
        except _SourceFailed:
            self.cache.record_outcome("unavailable")
            log_event("market_history_unavailable", level="WARNING", symbol=logged, reason=reason)
            raise HistoryUnavailable(sym, f"No past prices are available for {sym} right now") from None
        self.cache.record_outcome("sample_mock" if reason == "mock_mode" else "sample_fallback")
        if reason != "mock_mode":
            log_event("market_fallback", level="WARNING", symbol=logged, source=provider, data="history")
        return {"symbol": sym, **prices, "fetched_at": None,
                "freshness": {"status": "fallback", "as_of": prices["days"][-1], "provider": provider},
                "cache_status": "fallback"}

    def _yfinance(self, sym: str) -> dict:
        try:
            raw = self._yf_fetch(sym, self.settings.market_timeout_seconds)
        except Exception as exc:   # yfinance is unofficial and can fail in any way  # noqa: BLE001
            raise _SourceFailed("error", type(exc).__name__) from None
        if raw is None:
            raise _SourceFailed("no_data")
        return _check_figures(raw)

    def _sample(self, sym: str, reason: str, logged: str | None = None) -> Quote:
        logged = logged or sym
        samples, provider = _load_samples(self._sample_path)
        raw = samples.get(sym)
        if raw is None:
            self.cache.record_outcome("unavailable")
            log_event("market_quote_unavailable", level="WARNING", symbol=logged, reason=reason)
            raise QuoteUnavailable(sym, f"No quote is available for {sym} right now")
        try:
            figures = _check_figures(raw)
        except _SourceFailed:
            self.cache.record_outcome("unavailable")
            log_event("market_sample_file_error", level="ERROR", path=self._sample_path.name, symbol=logged)
            raise QuoteUnavailable(sym, f"No quote is available for {sym} right now") from None
        self.cache.record_outcome("sample_mock" if reason == "mock_mode" else "sample_fallback")
        if reason != "mock_mode":
            log_event("market_fallback", level="WARNING", symbol=logged, source=provider)
        return {
            "symbol": sym, **figures,
            "fetched_at": None,
            "freshness": {"status": "fallback", "as_of": figures["trading_day"], "provider": provider},
            "cache_status": "fallback",
        }


_sample_cache: dict[Path, tuple[float, dict, str]] = {}


def _load_samples(path: Path) -> tuple[dict, str]:
    """``(quotes, provider)`` from the offline file, re-read when the file changes. The provider is
    ``snapshot`` for a file of real closes (``"kind": "snapshot"``), else ``sample_data``. A
    missing or malformed file logs an error and counts as empty, so a lookup reports the quote
    unavailable."""
    try:
        mtime = path.stat().st_mtime
        hit = _sample_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1], hit[2]
        data = json.loads(path.read_text(encoding="utf-8"))
        quotes = data["quotes"]
        if not isinstance(quotes, dict):
            raise TypeError("quotes must be a mapping")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log_event("market_sample_file_error", level="ERROR", path=path.name, exception=type(exc).__name__)
        return {}, "sample_data"
    provider = "snapshot" if data.get("kind") == "snapshot" else "sample_data"
    _sample_cache[path] = (mtime, quotes, provider)
    return quotes, provider


_sample_history_cache: dict[Path, tuple[float, tuple[list, dict, str]]] = {}


def _load_sample_history(path: Path) -> tuple[list, dict, str]:
    """``(days, closes by symbol, provider)`` from the offline history file, re-read when it changes. Each
    symbol's closes line up with ``days``, with null where it has no price. A bad file counts as empty."""
    try:
        mtime = path.stat().st_mtime
        hit = _sample_history_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        days, closes = data["days"], data["closes"]
        if not isinstance(days, list) or not isinstance(closes, dict):
            raise TypeError("days must be a list and closes a mapping")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log_event("market_sample_file_error", level="ERROR", path=path.name, exception=type(exc).__name__)
        return [], {}, "sample_data"
    loaded = (days, closes, "snapshot" if data.get("kind") == "snapshot" else "sample_data")
    _sample_history_cache[path] = (mtime, loaded)
    return loaded


_sample_fundamentals_cache: dict[Path, tuple[float, tuple[dict, str]]] = {}


def _load_sample_fundamentals(path: Path) -> tuple[dict, str]:
    """``(fundamentals by symbol, provider)`` from the offline file. A missing file is normal (it's built on
    request) and counts as empty without an error; a malformed one logs an error."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}, "sample_data"
    hit = _sample_fundamentals_cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data["fundamentals"]
        if not isinstance(entries, dict):
            raise TypeError("fundamentals must be a mapping")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log_event("market_sample_file_error", level="ERROR", path=path.name, exception=type(exc).__name__)
        return {}, "sample_data"
    loaded = (entries, "snapshot" if data.get("kind") == "snapshot" else "sample_data")
    _sample_fundamentals_cache[path] = (mtime, loaded)
    return loaded


# --------------------------------------------------------------------------- process-wide client

_client: MarketClient | None = None
_client_lock = threading.Lock()


def get_market_client() -> MarketClient:
    """The one client per process, so every session shares the cache and the Alpha Vantage counter.
    It reads settings on each call; the cache TTL and limits are fixed when it's created."""
    global _client
    with _client_lock:
        if _client is None:
            _client = MarketClient()
            register_cache(_client.cache)   # the Admin view's cache dashboard reads it from here
        return _client


def reset_market_client() -> None:
    """Drop the shared client (tests, or after changing the cache TTL or limits)."""
    global _client
    with _client_lock:
        _client = None
        unregister_cache(CACHE_NAME)


def get_quote(symbol: str, *, holding: bool = False) -> Quote:
    """A quote for ``symbol`` through the shared client. Raises ``InvalidSymbol``,
    ``SymbolNotFound`` or ``QuoteUnavailable``."""
    return get_market_client().get_quote(symbol, holding=holding)


def alpha_vantage_calls_left() -> int | None:
    """Alpha Vantage calls left today by the local counter, or None when it isn't used (no key, or mock mode)."""
    client = get_market_client()
    s = client.settings
    if not s.key("alpha_vantage_api_key") or s.source_mode("market") == "mock":
        return None
    return max(0, client.limiter.per_day - client.limiter.used_today)


def get_history(symbol: str, *, holding: bool = False) -> History:
    """Daily closes for ``symbol`` through the shared client. Raises ``InvalidSymbol`` or
    ``HistoryUnavailable``."""
    return get_market_client().get_history(symbol, holding=holding)


def get_fundamentals(symbol: str) -> Fundamentals:
    """Fundamentals for ``symbol`` through the shared client. Raises ``InvalidSymbol`` or
    ``FundamentalsUnavailable``."""
    return get_market_client().get_fundamentals(symbol)


# Endings people leave out of a company's name, and the everyday words a shortened name may not be.
_NAME_ENDINGS = frozenset("inc inc. incorporated corporation company companies co. plc and & class a b c platforms motor wholesale "
                          "holdings systems technologies laboratories group global communications international health "
                          "financial energy".split())
_EVERYDAY_WORDS = frozenset({"american", "booking", "charter", "southern", "target"})
_OTHER_NAMES = {"Google": "GOOGL", "Facebook": "META", "Disney": "DIS", "JPMorgan": "JPM", "Exxon": "XOM", "Berkshire": "BRK.B", "Pepsi": "PEP"}
_ABOUT_A_STOCK_RE = re.compile(r"\b(?:stocks?|shares?|prices?|trading|doing|done|buy|sell|own|hold|news|headlines?|p/?e|dividends?)\b", re.I)


def company_symbols(text: str, path: Path | None = None) -> list[str]:
    """The tickers of the companies ``text`` names, in its order, from the names in the offline quotes file. A name in
    lower case counts only beside a word such as "stock" or "doing", so "apple pie" isn't Apple."""
    names = dict(_OTHER_NAMES)
    for symbol, quote in _load_samples(path or SAMPLE_QUOTES_PATH)[0].items():
        if quote.get("type") != "stock" or not quote.get("name"):
            continue
        words = quote["name"].removeprefix("The ").replace(".com", "").split()
        while len(words) > 1 and words[-1].lower() in _NAME_ENDINGS and " ".join(words[:-1]).lower() not in _EVERYDAY_WORDS:
            words.pop()
        if " ".join(words).lower() not in _EVERYDAY_WORDS:
            names[" ".join(words)] = symbol
    lower_case_counts = bool(_ABOUT_A_STOCK_RE.search(text))
    found = []
    for name, symbol in names.items():
        match = re.search(rf"(?<!\w){re.escape(name)}(?!\w)(?!(?: credit| debit)? cards?\b)", text, re.I)   # not "a Visa card"
        if match and (lower_case_counts or not match.group()[0].islower()):
            found.append((match.start(), symbol))
    return list(dict.fromkeys(symbol for _, symbol in sorted(found)))


def security_name(symbol: str, path: Path | None = None) -> str | None:
    """The company or fund name of a symbol in the offline quotes file, or None. It makes a news search
    for a short ticker such as ``V`` or ``O`` find the right company."""
    name = (_load_samples(path or SAMPLE_QUOTES_PATH)[0].get(symbol) or {}).get("name")
    return str(name) if name else None
