"""TTL cache, the market-data client and its fallback chain, and the per-source data switch.
Every external call is faked: HTTP, yfinance, and both clocks."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from types import MappingProxyType

import pandas as pd
import pytest
import requests

from src.core.config import ConfigError, Settings, load_settings
from src.data import market_api
from src.data.cache import TTLCache, register_cache, registered_caches, unregister_cache
from src.data.market_api import (
    InvalidSymbol,
    MarketClient,
    QuoteUnavailable,
    RateLimiter,
    SymbolNotFound,
    normalize_symbol,
)

FAKE_AV_KEY = "AV-FAKE-KEY-123456"
NOW = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
TTL = 30 * 60


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class Response:
    def __init__(self, payload=None, status_code=200, bad_json=False):
        self.status_code, self._payload, self._bad = status_code, payload, bad_json

    def json(self):
        if self._bad:
            raise ValueError("not JSON")
        return self._payload


class FakeHTTP:
    """Returns (or raises) the queued items in order, then repeats the last one."""

    def __init__(self, *items):
        self.items, self.calls = list(items), []

    def __call__(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "timeout": timeout})
        item = self.items[min(len(self.calls), len(self.items)) - 1]
        if isinstance(item, Exception):
            raise item
        return item


class FakeYF:
    def __init__(self, result=None, error: Exception | None = None):
        self.result, self.error, self.calls = result, error, []

    def __call__(self, symbol, timeout):
        self.calls.append((symbol, timeout))
        if self.error:
            raise self.error
        return self.result


def av_quote(sym="AAPL", price="230.1000", change="1.6000", pct="0.7002%", day="2026-12-14", volume="51234567"):
    return Response({"Global Quote": {
        "01. symbol": sym, "05. price": price, "06. volume": volume, "07. latest trading day": day,
        "09. change": change, "10. change percent": pct,
    }})


AV_UNKNOWN = Response({"Global Quote": {}})   # Alpha Vantage's reply for a symbol it doesn't have
YF_QUOTE = {"price": 229.5, "change": 1.0, "change_pct": 0.44, "volume": 1000, "trading_day": "2026-12-14"}


def settings(**overrides) -> Settings:
    base = {"alpha_vantage_api_key": FAKE_AV_KEY,
            "data_sources": MappingProxyType({"market": "live", "news": "live"})}
    return Settings(**{**base, **overrides})


def client(http=None, yf=None, s=None, mono=None, wall=None, **kw) -> MarketClient:
    mono, wall = mono or Clock(), wall or Clock(NOW.timestamp())
    return MarketClient(
        settings=s or settings(),
        cache=TTLCache(TTL, clock=mono),
        limiter=RateLimiter(5, 25, clock=wall),
        http_get=http or FakeHTTP(av_quote()),
        yf_fetch=yf or FakeYF(YF_QUOTE),
        now=lambda: NOW,
        **kw,
    )


# --------------------------------------------------------------------------- TTLCache


def test_cache_hit_within_ttl_and_expiry_at_ttl():
    clock = Clock()
    cache = TTLCache(TTL, clock=clock)
    cache.set("k", 1)
    clock.advance(TTL - 1)
    assert cache.get("k") == 1
    clock.advance(1)                       # exactly 30 minutes old: expired
    assert cache.get("k") is None
    assert cache.get_stale("k") == 1       # still there for the fallback
    assert cache.get("missing") is None and cache.get_stale("missing") is None


def test_cache_set_refreshes_and_oldest_entry_is_dropped_beyond_the_limit():
    clock = Clock()
    cache = TTLCache(TTL, clock=clock, max_entries=2)
    cache.set("a", 1)
    clock.advance(TTL)
    cache.set("a", 2)                      # re-set: fresh again
    assert cache.get("a") == 2
    cache.set("b", 3)
    cache.set("c", 4)
    assert cache.get_stale("a") is None and len(cache) == 2


@pytest.mark.parametrize("kwargs", [{"ttl_seconds": 0}, {"ttl_seconds": 10, "max_entries": 0}])
def test_cache_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        TTLCache(**kwargs)


def test_cache_is_thread_safe():
    cache = TTLCache(TTL, max_entries=10_000)

    def work(n):
        for i in range(500):
            cache.set(f"{n}-{i}", i)
            assert cache.get(f"{n}-{i}") == i

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(cache) == 8 * 500


# --------------------------------------------------------------------------- symbols and limits


@pytest.mark.parametrize("raw, expected", [("aapl", "AAPL"), (" $msft ", "MSFT"), ("BRK.B", "BRK.B"), ("BF-B", "BF-B")])
def test_symbols_are_normalized(raw, expected):
    assert normalize_symbol(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "AAPL MSFT", "TOOLONGSYMBOL", "AA$PL", "<script>"])
def test_invalid_symbols_are_rejected_before_any_call(raw):
    http, yf = FakeHTTP(av_quote()), FakeYF(YF_QUOTE)
    with pytest.raises(InvalidSymbol):
        client(http, yf).get_quote(raw)
    assert http.calls == [] and yf.calls == []


def test_rate_limiter_per_minute_and_per_day():
    wall = Clock(NOW.timestamp())
    limiter = RateLimiter(per_minute=5, per_day=7, clock=wall)
    assert [limiter.try_acquire() for _ in range(6)] == [True] * 5 + [False]
    wall.advance(60)
    assert [limiter.try_acquire() for _ in range(3)] == [True, True, False]   # 7 a day
    assert limiter.used_today == 7
    wall.advance(24 * 3600)                                                   # next UTC day
    assert limiter.try_acquire() and limiter.used_today == 1


def test_rate_limiter_blocks():
    wall = Clock(NOW.timestamp())
    limiter = RateLimiter(5, 25, clock=wall)
    limiter.block_minute()
    assert not limiter.try_acquire()
    wall.advance(60)
    assert limiter.try_acquire()
    limiter.block_day()
    wall.advance(3600)
    assert not limiter.try_acquire()


# --------------------------------------------------------------------------- the six sources


def test_alpha_vantage_live_quote_is_cached_and_second_ask_makes_no_call():
    http, yf = FakeHTTP(av_quote()), FakeYF(YF_QUOTE)
    c = client(http, yf)
    first = c.get_quote("aapl")
    assert first["symbol"] == "AAPL" and first["price"] == 230.1 and first["change_pct"] == pytest.approx(0.7002)
    assert first["volume"] == 51234567 and first["trading_day"] == "2026-12-14"
    assert first["freshness"] == {"status": "live", "as_of": "2026-12-14", "provider": "alpha_vantage"}
    assert first["cache_status"] == "miss" and first["fetched_at"] == NOW.isoformat(timespec="seconds")
    assert http.calls[0]["params"] == {"function": "GLOBAL_QUOTE", "symbol": "AAPL", "apikey": FAKE_AV_KEY}
    assert http.calls[0]["timeout"] == 10

    second = c.get_quote("AAPL")
    assert len(http.calls) == 1 and yf.calls == []          # one external call for two asks
    assert second["freshness"]["status"] == "cached" and second["cache_status"] == "hit"
    assert second["price"] == first["price"] and second["fetched_at"] == first["fetched_at"]


def test_quote_expires_after_the_ttl_and_is_fetched_again():
    mono, http = Clock(), FakeHTTP(av_quote(), av_quote(price="231.0000"))
    c = client(http, mono=mono)
    c.get_quote("AAPL")
    mono.advance(TTL)
    again = c.get_quote("AAPL")
    assert len(http.calls) == 2 and again["price"] == 231.0 and again["freshness"]["status"] == "live"


@pytest.mark.parametrize("response", [
    Response({"Note": "Thank you for using Alpha Vantage! Our standard API call frequency is 5 calls per minute."}),
    Response({"Information": "We have detected your API key ... rate limit is 25 requests per day."}),
    Response(status_code=503),
    Response(bad_json=True),
    Response(["not", "a", "dict"]),
    Response({"Global Quote": {"01. symbol": "AAPL"}}),                       # fields missing
    Response({"Global Quote": {**av_quote()._payload["Global Quote"], "05. price": "n/a"}}),
    Response({"Error Message": "Invalid API call."}),
    requests.Timeout("slow"),
    requests.ConnectionError("down"),
])
def test_alpha_vantage_failures_move_on_to_yfinance(response):
    http, yf = FakeHTTP(response), FakeYF(YF_QUOTE)
    quote = client(http, yf).get_quote("AAPL")
    assert quote["freshness"] == {"status": "live", "as_of": "2026-12-14", "provider": "yfinance"}
    assert quote["price"] == 229.5 and len(yf.calls) == 1


def test_rate_limit_response_stops_further_alpha_vantage_calls():
    wall = Clock(NOW.timestamp())
    http = FakeHTTP(Response({"Information": "Our standard API rate limit is 25 requests per day."}))
    c = client(http, FakeYF(YF_QUOTE), wall=wall)
    c.get_quote("AAPL")
    c.get_quote("MSFT")
    assert len(http.calls) == 1                               # straight to yfinance afterwards


def test_daily_counter_sends_the_26th_call_to_yfinance():
    wall = Clock(NOW.timestamp())
    http, yf = FakeHTTP(av_quote()), FakeYF(YF_QUOTE)
    c = client(http, yf, wall=wall)
    for i in range(26):
        wall.advance(13)                                      # under 5 a minute
        c.get_quote(f"T{i}")
    assert len(http.calls) == 25 and len(yf.calls) == 1


def test_no_alpha_vantage_key_skips_it():
    http, yf = FakeHTTP(av_quote()), FakeYF(YF_QUOTE)
    quote = client(http, yf, s=settings(alpha_vantage_api_key="")).get_quote("AAPL")
    assert http.calls == [] and quote["freshness"]["provider"] == "yfinance"


def test_symbol_only_yfinance_knows_gets_its_quote():
    http, yf = FakeHTTP(AV_UNKNOWN), FakeYF(YF_QUOTE)
    quote = client(http, yf).get_quote("AAPL")
    assert quote["price"] == 229.5 and quote["freshness"]["provider"] == "yfinance"


def test_unknown_symbol_is_not_found_and_never_replaced_with_sample_data():
    http, yf = FakeHTTP(AV_UNKNOWN), FakeYF(None)
    with pytest.raises(SymbolNotFound):
        client(http, yf).get_quote("MSFT")                    # MSFT is in quotes.json, but not used
    assert len(http.calls) == len(yf.calls) == 1


def test_symbol_is_not_called_unknown_when_yfinance_is_down():
    with pytest.raises(QuoteUnavailable):
        client(FakeHTTP(AV_UNKNOWN), FakeYF(error=RuntimeError("down"))).get_quote("ZZZZ")


def test_symbol_quoted_before_keeps_its_expired_quote_when_no_source_has_it():
    mono = Clock()
    c = client(FakeHTTP(av_quote(), AV_UNKNOWN), FakeYF(None), mono=mono)
    c.get_quote("AAPL")
    mono.advance(TTL + 60)
    quote = c.get_quote("AAPL")
    assert quote["price"] == 230.1 and quote["freshness"]["status"] == "fallback"


@pytest.mark.parametrize("yf", [FakeYF(error=RuntimeError("yahoo changed its API")), FakeYF(None),
                                FakeYF({"price": "abc"})])
def test_expired_cache_is_served_as_fallback_with_its_original_time(yf):
    mono = Clock()
    http = FakeHTTP(av_quote(), requests.Timeout("slow"))
    c = client(http, yf, mono=mono)
    c.get_quote("AAPL")
    mono.advance(TTL + 60)
    quote = c.get_quote("AAPL")
    assert quote["freshness"] == {"status": "fallback", "as_of": "2026-12-14", "provider": "alpha_vantage"}
    assert quote["cache_status"] == "fallback" and quote["fetched_at"] == NOW.isoformat(timespec="seconds")
    assert quote["price"] == 230.1


def test_both_providers_failing_serves_a_labelled_sample_quote():
    quote = client(FakeHTTP(requests.Timeout("x")), FakeYF(error=RuntimeError("x"))).get_quote("AAPL")
    assert quote["freshness"] == {"status": "fallback", "as_of": "2026-12-11", "provider": "sample_data"}
    assert quote["cache_status"] == "fallback" and quote["fetched_at"] is None and quote["price"] == 228.5


def test_nothing_anywhere_raises_quote_unavailable():
    with pytest.raises(QuoteUnavailable):
        client(FakeHTTP(requests.Timeout("x")), FakeYF(None)).get_quote("ZZZZ")


def test_fallbacks_are_never_cached_as_fresh():
    mono, http = Clock(), FakeHTTP(requests.Timeout("x"), av_quote())
    c = client(http, FakeYF(None), mono=mono)
    assert c.get_quote("AAPL")["freshness"]["provider"] == "sample_data"
    assert c.get_quote("AAPL")["freshness"]["status"] == "live"   # tried the providers again


def test_mock_mode_reads_samples_and_makes_no_calls():
    http, yf = FakeHTTP(av_quote()), FakeYF(YF_QUOTE)
    s = settings(data_sources=MappingProxyType({"market": "mock", "news": "live"}))
    quote = client(http, yf, s=s).get_quote("VTI")
    assert quote["freshness"]["provider"] == "sample_data" and http.calls == [] and yf.calls == []
    with pytest.raises(QuoteUnavailable):
        client(http, yf, s=s).get_quote("ZZZZ")
    assert http.calls == [] and yf.calls == []


def test_malformed_sample_file_reports_unavailable(tmp_path):
    bad = tmp_path / "quotes.json"
    bad.write_text("{not json", encoding="utf-8")
    s = settings(data_sources=MappingProxyType({"market": "mock", "news": "live"}))
    with pytest.raises(QuoteUnavailable):
        client(s=s, sample_path=bad).get_quote("AAPL")
    bad.write_text(json.dumps({"quotes": {"AAPL": {"price": "oops"}}}), encoding="utf-8")
    with pytest.raises(QuoteUnavailable):
        client(s=s, sample_path=bad).get_quote("AAPL")


def test_logs_name_the_failure_but_never_the_key(capsys):
    client(FakeHTTP(requests.ConnectionError(f"https://x/?apikey={FAKE_AV_KEY}")), FakeYF(None)).get_quote("AAPL")
    err = capsys.readouterr().err
    records = [json.loads(line) for line in err.splitlines() if line.strip()]
    failed = [r for r in records if r["event"] == "market_source_failed"]
    assert {r["provider"] for r in failed} == {"alpha_vantage", "yfinance"}
    assert any(r["event"] == "market_fallback" and r["source"] == "sample_data" for r in records)
    assert FAKE_AV_KEY not in err


# --------------------------------------------------------------------------- yfinance adapter


def test_yfinance_adapter_reads_the_last_two_closes(monkeypatch):
    import yfinance

    index = pd.to_datetime(["2026-12-11", "2026-12-14"])
    frame = pd.DataFrame({"Close": [100.0, 102.0], "Volume": [10, 20]}, index=index)
    calls = []

    class Ticker:
        def __init__(self, symbol):
            calls.append(symbol)

        def history(self, **kwargs):
            calls.append(kwargs["timeout"])
            return frame

    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    raw = market_api._fetch_yfinance("AAPL", 7)
    assert raw == {"price": 102.0, "change": 2.0, "change_pct": 2.0, "volume": 20, "trading_day": "2026-12-14"}
    assert calls == ["AAPL", 7]
    assert market_api._fetch_yfinance("BRK.B", 7) == raw and calls[2:] == ["BRK-B", 7]   # Yahoo spells it with a hyphen
    monkeypatch.setattr(yfinance, "Ticker", lambda s: type("T", (), {"history": lambda self, **k: frame.iloc[:1]})())
    assert market_api._fetch_yfinance("AAPL", 7) is None     # one close: no change to report


# --------------------------------------------------------------------------- sample file and shared client


def test_sample_file_is_well_formed():
    data = json.loads(market_api.SAMPLE_QUOTES_PATH.read_text(encoding="utf-8"))
    assert "not real market data" in data["_note"].lower()
    assert 8 <= len(data["quotes"]) <= 12
    for sym, q in data["quotes"].items():
        assert normalize_symbol(sym) == sym
        assert q["trading_day"] == data["as_of"]
        prev = q["price"] - q["change"]
        assert q["change_pct"] == pytest.approx(q["change"] / prev * 100, abs=0.01)


def test_module_get_quote_uses_one_shared_client_in_mock_mode():
    first = market_api.get_quote("AAPL")             # conftest sets DATA_MODE=mock
    assert first["freshness"]["provider"] == "sample_data"
    assert market_api.get_market_client() is market_api.get_market_client()


# --------------------------------------------------------------------------- the offline snapshot

from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

from src.data import build_quote_snapshot as snap  # noqa: E402

SHIPPED_QUOTES = Path(snap.__file__).resolve().parent / "mock_market_data" / "quotes.json"


def test_tests_read_the_fixed_made_up_file_not_the_shipped_snapshot():
    assert market_api.SAMPLE_QUOTES_PATH.name == "sample_quotes.json"          # conftest's fixture
    assert MarketClient()._sample_path == market_api.SAMPLE_QUOTES_PATH       # read when a client is made


def test_shipped_snapshot_holds_real_closes_for_every_listed_and_sample_portfolio_ticker():
    import csv

    data = json.loads(SHIPPED_QUOTES.read_text(encoding="utf-8"))
    assert data["kind"] == "snapshot" and data["source"] == "yfinance" and "not live" in data["_note"].lower()
    quotes = data["quotes"]
    assert len(quotes) >= 0.8 * len(snap.SYMBOLS) and set(quotes) <= {s for s, _, _ in snap.SYMBOLS}
    for sym, q in quotes.items():
        assert normalize_symbol(sym) == sym
        assert market_api._check_figures(q)["price"] > 0                          # the app accepts every row
        assert q["name"] and q["type"] in snap.TYPES
        assert q["trading_day"] <= data["generated_at"][:10]
        prev = q["price"] - q["change"]
        assert q["change_pct"] == pytest.approx(q["change"] / prev * 100, abs=0.05)
    held = {row["ticker"] for f in (SHIPPED_QUOTES.parents[1] / "sample_portfolios").glob("*.csv")
            for row in csv.DictReader(f.open(encoding="utf-8"))}
    assert held <= set(quotes)                                                   # every sample portfolio prices offline


def test_symbol_list_has_no_duplicates_and_only_known_types():
    symbols = [s for s, _, _ in snap.SYMBOLS]
    assert len(symbols) == len(set(symbols))
    assert all(normalize_symbol(s) == s and name and kind in snap.TYPES for s, name, kind in snap.SYMBOLS)


def test_a_snapshot_file_is_labelled_as_real_closes_not_sample_data(tmp_path):
    from src.agents.market import source_label

    path = tmp_path / "quotes.json"
    path.write_text(json.dumps({"kind": "snapshot", "quotes": {"VTI": {
        "price": 300.5, "change": 1.5, "change_pct": 0.5, "volume": 10, "trading_day": "2026-12-17",
        "name": "Vanguard Total Stock Market ETF", "type": "etf"}}}), encoding="utf-8")
    s = settings(data_sources=MappingProxyType({"market": "mock", "news": "live"}))
    quote = client(s=s, sample_path=path).get_quote("VTI")
    assert quote["freshness"] == {"status": "fallback", "as_of": "2026-12-17", "provider": "snapshot"}
    assert quote["price"] == 300.5 and "name" not in quote                    # the quote format is unchanged
    assert source_label(quote) == "offline snapshot: the real close on 2026-12-17, not live"
    live_failed = client(FakeHTTP(requests.Timeout("x")), FakeYF(None), sample_path=path).get_quote("VTI")
    assert live_failed["freshness"]["provider"] == "snapshot"                  # also the last fallback


def test_yahoo_spells_class_shares_with_a_hyphen():
    assert snap.yahoo_symbol("BRK.B") == "BRK-B" and snap.yahoo_symbol("AAPL") == "AAPL"


@pytest.mark.parametrize("now, expected", [
    (datetime(2026, 12, 18, 16, 40, tzinfo=timezone.utc), date(2026, 12, 17)),   # 11:40 in New York: market open
    (datetime(2026, 12, 18, 23, 5, tzinfo=timezone.utc), date(2026, 12, 18)),    # 18:05 in New York: settled
    (datetime(2026, 12, 19, 3, 0, tzinfo=timezone.utc), date(2026, 12, 18)),     # still the 18th in New York
])
def test_last_settled_day_is_new_york_time(now, expected):
    assert snap.last_settled_day(now) == expected


def test_quote_from_closes_matches_the_live_yfinance_figures():
    rows = [(date(2026, 12, 15), 100.0, 5e6), (date(2026, 12, 16), 98.0, 6e6), (date(2026, 12, 17), 99.47, 7e6)]
    assert snap.quote_from_closes(rows, "stock") == {
        "price": 99.47, "change": 1.47, "change_pct": 1.5, "volume": 7_000_000, "trading_day": "2026-12-17"}
    fund = snap.quote_from_closes(rows, "mutual_fund")
    assert fund["volume"] is None                                               # funds have no trading volume


def test_quote_from_closes_skips_unfinished_days_and_bad_rows():
    rows = [(date(2026, 12, 16), 98.0, 1.0), (date(2026, 12, 17), float("nan"), 1.0),
            (date(2026, 12, 17), 99.0, float("nan")), (date(2026, 12, 18), 120.0, 1.0)]
    q = snap.quote_from_closes(rows, "etf", settled=date(2026, 12, 17))
    assert q["price"] == 99.0 and q["trading_day"] == "2026-12-17" and q["volume"] is None
    assert snap.quote_from_closes(rows[:1], "etf") is None                      # one close: no change to report
    assert snap.quote_from_closes([(date(2026, 12, 16), 0.0, 1.0), (date(2026, 12, 17), 5.0, 1.0)], "etf") is None


def _fake_fetch(symbols):
    rows = [(date(2026, 12, 16), 10.0, 100.0), (date(2026, 12, 17), 11.0, 200.0)]
    return {s: rows for s in symbols if s not in {"AAPL", "BRK-B"}}


def test_build_snapshot_names_each_quote_and_lists_what_yahoo_missed():
    now = datetime(2026, 12, 18, 16, 40, tzinfo=timezone.utc)
    data, missing = snap.build_snapshot(_fake_fetch, now)
    assert missing == ["AAPL", "BRK.B"]
    assert data["kind"] == "snapshot" and data["as_of"] == "2026-12-17" and data["generated_at"] == now.isoformat()
    assert list(data["quotes"]) == sorted(data["quotes"]) and "MSFT" in data["quotes"]
    assert data["quotes"]["MSFT"] == {"price": 11.0, "change": 1.0, "change_pct": 10.0, "volume": 200,
                                      "trading_day": "2026-12-17", "name": "Microsoft Corporation", "type": "stock"}


def test_main_writes_the_file_and_never_replaces_it_after_a_failed_download(tmp_path, capsys):
    out = tmp_path / "quotes.json"
    now = lambda: datetime(2026, 12, 18, 23, 30, tzinfo=timezone.utc)  # noqa: E731
    assert snap.main(["--out", str(out)], fetch=_fake_fetch, now=now) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["quotes"]) == len(snap.SYMBOLS) - 2
    assert "Not returned by Yahoo, left out: AAPL, BRK.B" in capsys.readouterr().out
    before = out.read_text(encoding="utf-8")
    assert snap.main(["--out", str(out)], fetch=lambda symbols: {}, now=now) == 1
    assert out.read_text(encoding="utf-8") == before
    assert "was not changed" in capsys.readouterr().err


def test_fetch_closes_reads_one_batch_download(monkeypatch):
    import sys
    import types

    index = pd.to_datetime(["2026-12-16", "2026-12-17"])
    frame = pd.concat({"AAPL": pd.DataFrame({"Close": [10.0, 11.0], "Volume": [5.0, float("nan")]}, index=index),
                       "VTI": pd.DataFrame({"Close": [float("nan"), 7.0], "Volume": [1.0, 2.0]}, index=index)},
                      axis=1)
    calls = []
    fake = types.SimpleNamespace(download=lambda symbols, **kw: calls.append((symbols, kw)) or frame)
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    out = snap.fetch_closes(["AAPL", "VTI", "ZZZZ"], timeout=5)
    assert len(calls) == 1 and calls[0][1]["group_by"] == "ticker" and calls[0][1]["timeout"] == 5
    assert out["AAPL"] == [(date(2026, 12, 16), 10.0, 5.0), (date(2026, 12, 17), 11.0, None)]
    assert out["VTI"] == [(date(2026, 12, 17), 7.0, 2.0)] and "ZZZZ" not in out


# --------------------------------------------------------------------------- settings: the per-source switch


def _load(tmp_path, yaml_text: str, environ: dict | None = None) -> Settings:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml_text, encoding="utf-8")
    return load_settings(environ=environ or {}, config_path=cfg, env_file=None)


@pytest.mark.parametrize("yaml_text, environ, expected", [
    ("data: {mode: mock, sources: {market: live}}\n", {}, "live"),          # per source beats data.mode
    ("data: {mode: live, sources: {market: mock}}\n", {"DATA_MODE": "live"}, "mock"),
    ("data: {mode: live, sources: {market: live}}\n", {"DATA_MODE": "mock"}, "mock"),   # env mock wins
    ("data: {mode: mock}\n", {}, "mock"),                                     # not set: follows data.mode
    ("data: {mode: mock}\n", {"DATA_MODE": "live"}, "live"),
    ("data: {mode: live, sources: {market: MOCK}}\n", {}, "mock"),
    ("data: {mode: live, sources: null}\n", {}, "live"),
])
def test_source_mode_precedence(tmp_path, yaml_text, environ, expected):
    assert _load(tmp_path, yaml_text, environ).source_mode("market") == expected


@pytest.mark.parametrize("yaml_text, setting", [
    ("data: {sources: {market: sometimes}}\n", "data.sources.market"),
    ("data: {sources: {markets: live}}\n", "data.sources.markets"),
    ("data: {sources: [market]}\n", "data.sources"),
    ("market: {timeout_seconds: 0}\n", "market.timeout_seconds"),
    ("market: {alpha_vantage_per_day: -1}\n", "market.alpha_vantage_per_day"),
    ("market: {alpha_vantage_per_minute: 2.5}\n", "market.alpha_vantage_per_minute"),
    ("market: {max_tickers: 0}\n", "market.max_tickers"),
])
def test_invalid_market_settings_name_the_setting(tmp_path, yaml_text, setting):
    with pytest.raises(ConfigError, match=setting.replace(".", r"\.")):
        _load(tmp_path, yaml_text)


def test_market_settings_defaults_and_yaml(tmp_path):
    s = _load(tmp_path, "")
    assert (s.market_timeout_seconds, s.alpha_vantage_per_minute, s.alpha_vantage_per_day, s.market_max_tickers) == (10, 5, 25, 3)
    s = _load(tmp_path, "market: {timeout_seconds: 4, alpha_vantage_per_minute: 2, alpha_vantage_per_day: 9, max_tickers: 2}\n")
    assert (s.market_timeout_seconds, s.alpha_vantage_per_minute, s.alpha_vantage_per_day, s.market_max_tickers) == (4, 2, 9, 2)
    with pytest.raises(ValueError):
        s.source_mode("weather")


# =========================================================================== news

import tavily.errors as tavily_errors  # noqa: E402

from src.data import news_api  # noqa: E402
from src.data.news_api import NewsClient, NewsUnavailable, cache_key, clean_items  # noqa: E402

FAKE_TV_KEY = "tvly-FAKE-0123456789"


class FakeSearch:
    """Stands in for the Tavily call: returns (or raises) the queued items, then repeats the last."""

    def __init__(self, *items):
        self.items, self.calls = list(items), []

    def __call__(self, api_key, query, **kwargs):
        self.calls.append({"api_key": api_key, "query": query, **kwargs})
        item = self.items[min(len(self.calls), len(self.items)) - 1]
        if isinstance(item, Exception):
            raise item
        return item


def tavily_payload(*urls):
    return {"results": [{"title": f"Story {i}", "url": u, "content": f"Snippet {i}", "score": 0.9,
                         "published_date": "Mon, 15 Dec 2026 14:00:00 GMT"} for i, u in enumerate(urls, 1)]}


def news_settings(**overrides) -> Settings:
    base = {"tavily_api_key": FAKE_TV_KEY, "data_sources": MappingProxyType({"market": "live", "news": "live"})}
    return Settings(**{**base, **overrides})


def news_client(search=None, s=None, mono=None, **kw) -> NewsClient:
    return NewsClient(settings=s or news_settings(), cache=TTLCache(TTL, clock=mono or Clock()),
                      search_fn=search or FakeSearch(tavily_payload("https://a.com/1")), now=lambda: NOW, **kw)


def test_news_live_search_passes_our_key_and_settings():
    search = FakeSearch(tavily_payload("https://www.reuters.com/markets/1", "https://apnews.com/2"))
    result = news_client(search).search_news("  What's happening   in the markets today? ")
    assert search.calls == [{"api_key": FAKE_TV_KEY, "query": "What's happening in the markets today?",
                             "max_results": 5, "days": 3, "timeout": 10}]
    assert [i["url"] for i in result["items"]] == ["https://www.reuters.com/markets/1", "https://apnews.com/2"]
    first = result["items"][0]
    assert first == {"title": "Story 1", "url": "https://www.reuters.com/markets/1", "source": "reuters.com",
                     "published": "Mon, 15 Dec 2026 14:00:00 GMT", "snippet": "Snippet 1"}
    fetched = NOW.isoformat(timespec="seconds")
    assert result["freshness"] == {"status": "live", "as_of": fetched, "provider": "tavily"}
    assert result["fetched_at"] == fetched and result["cache_status"] == "miss"


def test_news_cache_hit_matches_case_spacing_and_trailing_punctuation():
    search = FakeSearch(tavily_payload("https://a.com/1"))
    client_ = news_client(search)
    client_.search_news("Market news today?")
    again = client_.search_news("  market   NEWS today ")
    assert len(search.calls) == 1
    assert again["freshness"]["status"] == "cached" and again["cache_status"] == "hit"
    assert cache_key("Market news today?", 5) == cache_key("market news today", 5) != cache_key("market news", 5)


def test_news_expires_after_the_ttl():
    mono, search = Clock(), FakeSearch(tavily_payload("https://a.com/1"))
    client_ = news_client(search, mono=mono)
    client_.search_news("fed rates")
    mono.advance(TTL)
    assert client_.search_news("fed rates")["freshness"]["status"] == "live" and len(search.calls) == 2


@pytest.mark.parametrize("failure", [
    tavily_errors.UsageLimitExceededError("monthly limit"), tavily_errors.InvalidAPIKeyError("bad key"),
    tavily_errors.BadRequestError("bad"), tavily_errors.ForbiddenError("no"), tavily_errors.TimeoutError(10),
    tavily_errors.MissingAPIKeyError(), requests.ConnectionError("down"), ValueError("not json"),
    {"no": "results"}, ["not", "a", "dict"], {"results": "nope"},
])
def test_news_api_failure_falls_back_to_labelled_sample_pages(failure):
    result = news_client(FakeSearch(failure)).search_news("market news")
    assert result["freshness"] == {"status": "fallback", "as_of": "2026-12-16", "provider": "sample_data"}
    assert result["cache_status"] == "fallback" and result["fetched_at"] is None
    assert len(result["items"]) == 5 and all(i["url"].startswith("https://") for i in result["items"])


def test_news_api_failure_serves_the_expired_cache_with_its_time():
    mono = Clock()
    client_ = news_client(FakeSearch(tavily_payload("https://a.com/1"), requests.Timeout("slow")), mono=mono)
    client_.search_news("fed rates")
    mono.advance(TTL + 1)
    stale = client_.search_news("fed rates")
    assert stale["freshness"] == {"status": "fallback", "as_of": NOW.isoformat(timespec="seconds"), "provider": "tavily"}
    assert stale["cache_status"] == "fallback" and stale["items"][0]["url"] == "https://a.com/1"


def test_news_without_a_tavily_key_makes_no_call():
    search = FakeSearch(tavily_payload("https://a.com/1"))
    result = news_client(search, s=news_settings(tavily_api_key="")).search_news("market news")
    assert search.calls == [] and result["freshness"]["provider"] == "sample_data"


def test_news_no_results_is_an_honest_empty_answer_and_is_cached():
    search = FakeSearch({"results": []})
    client_ = news_client(search)
    result = client_.search_news("zzqx nothing")
    assert result["items"] == [] and result["freshness"]["status"] == "live"
    assert client_.search_news("zzqx nothing")["cache_status"] == "hit" and len(search.calls) == 1


def test_unsafe_and_duplicate_links_are_removed():
    raw = [
        {"title": "ok", "url": "https://www.example.com/a/", "content": "x"},
        {"title": "dup: www, slash, fragment", "url": "https://example.com/a#top", "content": "x"},
        {"title": "js", "url": "javascript:alert(1)"},
        {"title": "ftp", "url": "ftp://example.com/f"},
        {"title": "relative", "url": "/news/1"},
        {"title": "mail", "url": "mailto:a@b.c"},
        {"title": "no url"},
        "not a dict",
        {"title": "", "url": "HTTP://Other.org/b?id=2#x", "content": "  lots   of   space "},
    ]
    items = clean_items(raw, limit=10)
    assert [i["url"] for i in items] == ["https://www.example.com/a/", "http://other.org/b?id=2"]
    assert items[1]["title"] == "other.org" and items[1]["snippet"] == "lots of space"
    assert len(clean_items([{"url": f"https://x.com/{n}"} for n in range(9)], limit=3)) == 3


def test_news_mock_mode_makes_no_network_call():
    search = FakeSearch(tavily_payload("https://a.com/1"))
    s = news_settings(data_sources=MappingProxyType({"market": "live", "news": "mock"}))
    result = news_client(search, s=s).search_news("market news")
    assert search.calls == [] and result["freshness"]["provider"] == "sample_data"


def test_news_unavailable_when_search_fails_and_samples_are_broken(tmp_path):
    bad = tmp_path / "news.json"
    bad.write_text("{broken", encoding="utf-8")
    with pytest.raises(NewsUnavailable):
        news_client(FakeSearch(requests.Timeout("x")), sample_path=bad).search_news("market news")
    with pytest.raises(ValueError):
        news_client().search_news("   ")


def test_news_logs_never_contain_the_key(capsys):
    news_client(FakeSearch(tavily_errors.InvalidAPIKeyError(f"key {FAKE_TV_KEY} rejected"))).search_news("x news")
    err = capsys.readouterr().err
    records = [json.loads(line) for line in err.splitlines() if line.strip()]
    assert any(r["event"] == "news_source_failed" and r["exception"] == "InvalidAPIKeyError" for r in records)
    assert FAKE_TV_KEY not in err


def test_tavily_adapter_passes_the_key_and_news_topic(monkeypatch):
    import tavily

    seen = {}

    class Client:
        def __init__(self, api_key=None):
            seen["api_key"] = api_key

        def search(self, query, **kwargs):
            seen.update(query=query, **kwargs)
            return {"results": []}

    monkeypatch.setattr(tavily, "TavilyClient", Client)
    news_api._tavily_search(FAKE_TV_KEY, "fed", max_results=4, days=2, timeout=7)
    assert seen == {"api_key": FAKE_TV_KEY, "query": "fed", "topic": "news", "days": 2, "max_results": 4,
                    "search_depth": "basic", "timeout": 7}


def test_news_sample_file_is_well_formed():
    data = json.loads(news_api.SAMPLE_NEWS_PATH.read_text(encoding="utf-8"))
    assert "not news headlines" in data["_note"].lower()
    items = data["items"]
    assert 5 <= len(items) <= 6 and len(clean_items(items, 10)) == len(items)   # all safe, none duplicated
    assert all(i["url"].startswith("https://") and i["published"] is None for i in items)


def test_module_search_news_uses_one_shared_client_in_mock_mode():
    assert news_api.search_news("market news")["freshness"]["provider"] == "sample_data"
    assert news_api.get_news_client() is news_api.get_news_client()


def test_news_settings_defaults_yaml_and_errors(tmp_path):
    s = _load(tmp_path, "")
    assert (s.news_timeout_seconds, s.news_max_results, s.news_days) == (10, 5, 3)
    s = _load(tmp_path, "news: {timeout_seconds: 4, max_results: 8, days: 1}\n")
    assert (s.news_timeout_seconds, s.news_max_results, s.news_days) == (4, 8, 1)
    assert _load(tmp_path, "data: {mode: mock, sources: {news: live}}\n").source_mode("news") == "live"
    assert _load(tmp_path, "data: {sources: {news: live}}\n", {"DATA_MODE": "mock"}).source_mode("news") == "mock"
    for bad, name in [("news: {max_results: 0}", "news.max_results"), ("news: {max_results: 21}", "news.max_results"),
                      ("news: {days: 0}", "news.days"), ("news: {timeout_seconds: -1}", "news.timeout_seconds")]:
        with pytest.raises(ConfigError, match=name.replace(".", r"\.")):
            _load(tmp_path, bad + "\n")


# --------------------------------------------------------------------------- cache metrics (Admin view)


def test_cache_counts_hits_misses_expiries_and_stale_values():
    mono, wall = Clock(), Clock(1_700_000_000.0)
    cache = TTLCache(TTL, clock=mono, name="Quotes", wall_clock=wall)
    assert cache.get("a") is None                     # never stored: a miss
    cache.set("a", 1)
    assert cache.get("a") == 1                        # fresh: a hit
    mono.advance(TTL)
    assert cache.get("a") is None                     # expired: counted apart from a plain miss
    assert cache.get_stale("a") == 1 and cache.get_stale("zz") is None   # only a value served counts
    s = cache.stats()
    assert s["name"] == "Quotes" and s["counts"] == {"hits": 1, "misses": 1, "expired": 1, "stale_served": 1,
                                                     "writes": 1, "evictions": 0}
    assert s["lookups"] == 3 and s["hit_rate"] == pytest.approx(1 / 3)
    assert (s["entries"], s["fresh_entries"], s["ttl_seconds"], s["max_entries"]) == (1, 0, TTL, 1024)
    assert [e for _, e in s["events"]] == ["misses", "writes", "hits", "expired", "stale_served"]
    assert {t for t, _ in s["events"]} == {1_700_000_000.0} and s["since"] == 1_700_000_000.0


def test_cache_stats_per_key_with_age_and_time_left():
    mono = Clock()
    cache = TTLCache(TTL, clock=mono)
    cache.set("a", 1)
    mono.advance(600)
    cache.get("a"), cache.get("a"), cache.get("b")
    keys = {k["key"]: k for k in cache.stats()["keys"]}
    assert keys["a"]["fresh"] and keys["a"]["age_seconds"] == 600 and keys["a"]["expires_in_seconds"] == TTL - 600
    assert (keys["a"]["hits"], keys["a"]["writes"]) == (2, 1)
    assert keys["b"] == {"key": "b", "stored": False, "age_seconds": None, "fresh": False, "expires_in_seconds": None,
                         "hits": 0, "misses": 1, "expired": 0, "stale_served": 0, "writes": 0}
    assert [k["key"] for k in cache.stats()["keys"]] == ["a", "b"]     # busiest first
    assert cache.stats()["hit_rate"] == pytest.approx(2 / 3)
    assert TTLCache(TTL).stats()["hit_rate"] is None                    # no lookups yet


def test_cache_counts_evictions_and_bounds_its_per_key_counts():
    cache = TTLCache(TTL, clock=Clock(), max_entries=2)
    for key in "abc":
        cache.set(key, key)
    s = cache.stats()
    assert s["counts"]["evictions"] == 1 and {k["key"] for k in s["keys"]} == {"b", "c"}   # a's counts went with it
    for i in range(10):                                                  # lookups of keys never stored
        cache.get(f"x{i}")
    assert len(cache.stats()["keys"]) <= 2 * 2 + 2


def test_cache_records_outcomes_and_keeps_counts_until_reset():
    wall = Clock(1_700_000_000.0)
    cache = TTLCache(TTL, clock=Clock(), wall_clock=wall, max_events=3)
    assert cache.stats()["last_outcome"] is None
    cache.record_outcome("cache")
    cache.record_outcome("cache")
    wall.advance(5)
    cache.record_outcome("alpha_vantage")
    cache.set("a", 1)
    s = cache.stats()
    assert s["outcomes"] == {"cache": 2, "alpha_vantage": 1}
    assert s["last_outcome"] == {"source": "alpha_vantage", "at": 1_700_000_005.0}   # for the Admin view's Config
    assert [e for _, e in s["events"]] == ["source:cache", "source:alpha_vantage", "writes"]   # max_events kept
    cache.clear()
    assert len(cache) == 0 and cache.stats()["counts"]["writes"] == 1                       # clear keeps counts
    wall.advance(60)
    cache.reset_stats()
    s = cache.stats()
    assert s["outcomes"] == {} and s["events"] == [] and s["counts"]["writes"] == 0 and s["since"] == 1_700_000_065.0
    assert s["last_outcome"] is None
    with pytest.raises(ValueError):
        TTLCache(TTL, max_events=0)


def test_cache_registry_by_name():
    a, b = TTLCache(TTL, name="Test cache"), TTLCache(TTL, name="Test cache")
    register_cache(a)
    register_cache(b)                                    # same name: the newer one replaces it
    assert [c for c in registered_caches() if c.name == "Test cache"] == [b]
    unregister_cache("Test cache")
    unregister_cache("Test cache")                       # unknown name: no error
    assert all(c.name != "Test cache" for c in registered_caches())


def test_market_client_counts_how_each_quote_was_answered():
    mono = Clock()
    c = client(FakeHTTP(av_quote(), requests.Timeout("x")), FakeYF(None), mono=mono)
    c.get_quote("AAPL")                                  # Alpha Vantage
    c.get_quote("AAPL")                                  # cache
    mono.advance(TTL + 1)
    c.get_quote("AAPL")                                  # both fail: expired cache
    c.get_quote("MSFT")                                  # both fail, nothing cached: sample
    with pytest.raises(QuoteUnavailable):
        c.get_quote("ZZZZ")
    assert c.cache.stats()["outcomes"] == {"alpha_vantage": 1, "cache": 1, "expired_cache": 1,
                                           "sample_fallback": 1, "unavailable": 1}
    yf_client = client(FakeHTTP(requests.Timeout("x")), FakeYF(YF_QUOTE))
    yf_client.get_quote("AAPL")
    assert yf_client.cache.stats()["outcomes"] == {"yfinance": 1}
    mock = client(s=settings(data_sources=MappingProxyType({"market": "mock", "news": "live"})))
    mock.get_quote("VTI")
    assert mock.cache.stats()["outcomes"] == {"sample_mock": 1} and mock.cache.stats()["lookups"] == 0


def test_news_client_counts_how_each_search_was_answered():
    mono = Clock()
    c = news_client(FakeSearch(tavily_payload("https://a.com/1"), requests.Timeout("down")), mono=mono)
    c.search_news("markets")                             # Tavily
    c.search_news("markets")                             # cache
    mono.advance(TTL + 1)
    c.search_news("markets")                             # Tavily fails: expired cache
    c.search_news("bonds")                               # fails, nothing cached: sample pages
    assert c.cache.stats()["outcomes"] == {"tavily": 1, "cache": 1, "expired_cache": 1, "sample_fallback": 1}
    mock = news_client(s=news_settings(data_sources=MappingProxyType({"market": "live", "news": "mock"})))
    mock.search_news("markets")
    assert mock.cache.stats()["outcomes"] == {"sample_mock": 1}


def test_shared_clients_register_their_named_caches_and_reset_drops_them():
    m, n = market_api.get_market_client(), news_api.get_news_client()
    by_name = {c.name: c for c in registered_caches()}
    assert by_name["Market quotes"] is m.cache and by_name["News searches"] is n.cache
    assert m.cache.stats()["max_entries"] == 1024
    market_api.reset_market_client()
    news_api.reset_news_client()
    assert not {"Market quotes", "News searches"} & {c.name for c in registered_caches()}


# --------------------------------------------------------------------------- past prices

from src.data.market_api import HistoryUnavailable  # noqa: E402

ROWS = [("2026-12-11", 100.0), ("2026-12-14", 102.5)]
AV_DAILY = Response({"Time Series (Daily)": {"2026-12-14": {"4. close": "102.5"}, "2026-12-11": {"4. close": "100.0"}}})


def test_history_comes_from_yfinance_first_and_is_cached_apart_from_the_quote():
    http, yf = FakeHTTP(av_quote()), FakeYF(ROWS)
    c = client(http, yf_history=yf)
    h = c.get_history("$aapl")
    assert (h["symbol"], h["days"], h["closes"]) == ("AAPL", ["2026-12-11", "2026-12-14"], [100.0, 102.5])
    assert h["freshness"] == {"status": "live", "as_of": "2026-12-14", "provider": "yfinance"} and http.calls == []
    assert c.get_history("AAPL")["freshness"]["status"] == "cached" and len(yf.calls) == 1
    assert c.get_quote("AAPL")["price"] == 230.1                          # the quote has its own entry


@pytest.mark.parametrize("yf", [FakeYF(None), FakeYF(error=RuntimeError("x")), FakeYF([("bad day", 1.0)]),
                                FakeYF([("2026-12-11", 1.0), ("2026-12-14", -1.0)])])
def test_history_moves_on_to_alpha_vantage(yf):
    http = FakeHTTP(AV_DAILY)
    c = client(http, yf_history=yf)
    h = c.get_history("AAPL")
    assert h["freshness"]["provider"] == "alpha_vantage" and h["closes"] == [100.0, 102.5]   # oldest first
    assert http.calls[0]["params"]["function"] == "TIME_SERIES_DAILY" and c.limiter.used_today == 1


@pytest.mark.parametrize("payload", [
    {"Information": "25 requests per day"}, {}, {"Time Series (Daily)": {"2026-12-14": {}}},
    {"Time Series (Daily)": {"2026-12-11": {"4. close": "400"}, "2026-12-14": {"4. close": "100"}}},   # a 4-for-1 split
])
def test_history_falls_back_to_the_offline_file_or_says_unavailable(payload):
    c = client(FakeHTTP(Response(payload)), yf_history=FakeYF(None))
    h = c.get_history("AAPL")
    assert h["freshness"]["status"] == "fallback" and h["freshness"]["provider"] == "sample_data" and h["closes"][-1] == 228.5
    with pytest.raises(HistoryUnavailable):
        c.get_history("ZZZZ")


def test_history_serves_the_expired_cache_before_the_offline_file():
    mono, yf = Clock(), FakeYF(ROWS)
    c = client(FakeHTTP(requests.Timeout("x")), mono=mono, yf_history=yf)
    c.get_history("AAPL")
    mono.advance(TTL)
    yf.result = None
    h = c.get_history("AAPL")
    assert h["freshness"] == {"status": "fallback", "as_of": "2026-12-14", "provider": "yfinance"}


def test_mock_mode_history_makes_no_call_and_a_bad_file_is_unavailable(tmp_path):
    s = settings(data_sources=MappingProxyType({"market": "mock", "news": "live"}))
    http, yf = FakeHTTP(AV_DAILY), FakeYF(ROWS)
    assert client(http, s=s, yf_history=yf).get_history("VTI")["cache_status"] == "fallback"
    assert http.calls == [] and yf.calls == []
    for text in ("not json", '{"days": 1, "closes": {}}'):
        (tmp_path / "h.json").write_text(text, encoding="utf-8")
        with pytest.raises(HistoryUnavailable):
            client(s=s, history_path=tmp_path / "h.json").get_history("VTI")


def test_yfinance_history_adapter(monkeypatch):
    import yfinance

    asked = []
    frame = pd.DataFrame({"Close": [10.0, float("nan"), 11.0]}, index=pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-14"]))
    result = {"frame": frame}
    monkeypatch.setattr(yfinance, "Ticker", lambda s: asked.append(s) or type("T", (), {
        "history": lambda self, **k: asked.append(k) or result["frame"]})())
    assert market_api._fetch_yfinance_history("BRK.B", 7) == [("2026-12-10", 10.0), ("2026-12-14", 11.0)]
    assert asked[0] == "BRK-B" and asked[1]["period"] == "1y" and asked[1]["timeout"] == 7
    result["frame"] = frame.iloc[:0]
    assert market_api._fetch_yfinance_history("ZZZZ", 7) is None


@pytest.mark.parametrize("text, symbols", [
    ("How is Nvidia doing?", ["NVDA"]), ("Compare Tesla's price with Ford", ["TSLA", "F"]), ("is google stock up", ["GOOGL"]),
    ("Johnson & Johnson or AT&T?", ["JNJ", "T"]), ("How is Meta doing?", ["META"]), ("The Home Depot", ["HD"]),
    ("apple pie", []), ("my savings target", []), ("Target date funds", []), ("a visa for travel", []), ("Metaphor and Fordham", []),
    ("American stocks in general", []), ("southern Europe is booking up, stock up", []),
])
def test_company_symbols_finds_names_but_not_everyday_words(text, symbols):
    assert market_api.company_symbols(text, SHIPPED_QUOTES) == symbols


def test_company_symbols_is_empty_without_names(tmp_path):
    assert market_api.company_symbols("How is Apple doing?", tmp_path / "missing.json") == []


def test_shipped_history_matches_the_shipped_quotes():
    quotes = json.loads(SHIPPED_QUOTES.read_text(encoding="utf-8"))["quotes"]
    data = json.loads(SHIPPED_QUOTES.with_name("history.json").read_text(encoding="utf-8"))
    assert data["kind"] == "snapshot" and data["days"] == sorted(data["days"]) and set(data["closes"]) == set(quotes)
    for sym, closes in data["closes"].items():
        assert len(closes) == len(data["days"]), sym
        by_day = dict(zip(data["days"], closes))
        assert by_day[quotes[sym]["trading_day"]] == pytest.approx(quotes[sym]["price"], abs=0.02), sym


def test_build_history_stops_at_the_quotes_day_and_lines_symbols_up(tmp_path, monkeypatch):
    def fetch(symbols):
        rows = [(date(2026, 12, 16), 10.0, 1.0), (date(2026, 12, 17), 11.0, 1.0), (date(2026, 12, 18), 12.0, 1.0)]
        return {s: rows[1:] if s == "AAPL" else rows for s in symbols if s != "BRK-B"}

    now = datetime(2026, 12, 19, 3, 0, tzinfo=timezone.utc)
    data, missing = snap.build_history(fetch, now, date(2026, 12, 17))
    assert missing == ["AAPL", "BRK.B"] and data["days"] == ["2026-12-16", "2026-12-17"]   # AAPL: one close left
    out = tmp_path / "history.json"
    quotes = tmp_path / "quotes.json"
    quotes.write_text('{"as_of": "2026-12-17"}', encoding="utf-8")
    monkeypatch.setattr(snap, "OUT_PATH", quotes)
    assert snap.main(["--history", "--out", str(out)], fetch=fetch, now=lambda: now) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == data


# --------------------------------------------------------------------------- fundamentals

from src.data.market_api import FundamentalsUnavailable  # noqa: E402

YF_FUND = {"name": "Apple Inc.", "sector": "Technology", "category": None, "pe_ratio": 36.59, "dividend_yield_pct": 0.33,
           "week52_low": 243.42, "week52_high": 360.83}
AV_OVERVIEW = Response({"Symbol": "AAPL", "Name": "Apple Inc", "Sector": "TECHNOLOGY", "PERatio": "35.1",
                        "DividendYield": "0.0041", "52WeekHigh": "260.1", "52WeekLow": "169.2"})


def test_fundamentals_come_from_yfinance_first_and_are_cached():
    http, yf = FakeHTTP(AV_OVERVIEW), FakeYF(YF_FUND)
    c = client(http, yf_fundamentals=yf)
    f = c.get_fundamentals("aapl")
    assert (f["sector"], f["pe_ratio"], f["dividend_yield_pct"], f["week52_low"], f["week52_high"]) == (
        "Technology", 36.59, 0.33, 243.42, 360.83)
    assert f["freshness"]["provider"] == "yfinance" and f["range_from_closes"] is False and http.calls == []
    assert c.get_fundamentals("AAPL")["cache_status"] == "hit" and len(yf.calls) == 1


@pytest.mark.parametrize("yf", [FakeYF(None), FakeYF(error=RuntimeError("x")), FakeYF({"pe_ratio": "None"})])
def test_fundamentals_move_on_to_alpha_vantage(yf):
    http = FakeHTTP(AV_OVERVIEW)
    f = client(http, yf_fundamentals=yf).get_fundamentals("AAPL")
    assert f["freshness"]["provider"] == "alpha_vantage" and http.calls[0]["params"]["function"] == "OVERVIEW"
    assert (f["sector"], f["pe_ratio"], f["dividend_yield_pct"], f["week52_low"]) == ("Technology", 35.1, 0.41, 169.2)


def test_unknown_fundamentals_are_none_never_zero():
    raw = {"sector": "Energy", "pe_ratio": -4.0, "dividend_yield_pct": None, "week52_low": 50.0, "week52_high": 40.0}
    f = client(yf_fundamentals=FakeYF(raw)).get_fundamentals("XOM")
    assert f["sector"] == "Energy" and f["pe_ratio"] is None and f["dividend_yield_pct"] is None
    assert f["week52_low"] is None and f["week52_high"] is None   # a low above the high is dropped
    zero = client(http=FakeHTTP(Response({"Symbol": "AMZN", "DividendYield": "0", "PERatio": "None"})),
                  yf_fundamentals=FakeYF(None)).get_fundamentals("AMZN")
    assert zero["dividend_yield_pct"] == 0.0 and zero["pe_ratio"] is None   # pays no dividend: a real zero


def test_fundamentals_fall_back_to_the_offline_file_and_the_history():
    c = client(FakeHTTP(Response({})), yf_fundamentals=FakeYF(None))   # a fund: Alpha Vantage's overview is empty
    vti = c.get_fundamentals("VTI")
    assert vti["category"] == "Large Blend" and vti["pe_ratio"] is None and vti["cache_status"] == "fallback"
    msft = c.get_fundamentals("MSFT")   # no range in the file: worked out from the year of closes
    assert msft["range_from_closes"] and msft["week52_low"] <= msft["week52_high"]
    spy = c.get_fundamentals("SPY")     # not in the file at all: the range alone, from the closes
    assert spy["sector"] is None and spy["range_from_closes"] and spy["name"] is None
    with pytest.raises(FundamentalsUnavailable):
        c.get_fundamentals("ZZZZ")


def test_fundamentals_serve_the_expired_cache_and_mock_mode_makes_no_call(tmp_path):
    mono, yf = Clock(), FakeYF(YF_FUND)
    c = client(FakeHTTP(requests.Timeout("x")), mono=mono, yf_fundamentals=yf)
    c.get_fundamentals("AAPL")
    mono.advance(TTL)
    yf.result = None
    assert c.get_fundamentals("AAPL")["freshness"]["status"] == "fallback" and c.get_fundamentals("AAPL")["pe_ratio"] == 36.59
    s = settings(data_sources=MappingProxyType({"market": "mock", "news": "live"}))
    http, yf = FakeHTTP(AV_OVERVIEW), FakeYF(YF_FUND)
    f = client(http, s=s, yf_fundamentals=yf).get_fundamentals("AAPL")
    assert f["pe_ratio"] == 35.2 and http.calls == [] and yf.calls == []
    (tmp_path / "f.json").write_text("not json", encoding="utf-8")
    bad = client(s=s, fundamentals_path=tmp_path / "f.json").get_fundamentals("AAPL")
    assert bad["pe_ratio"] is None and bad["range_from_closes"]   # a bad file counts as empty


def test_yfinance_fundamentals_adapter(monkeypatch):
    import yfinance

    info = {"shortName": "SPDR", "category": "Large Blend", "trailingPE": 22.1, "dividendYield": 1.03,
            "fiftyTwoWeekLow": 600.0, "fiftyTwoWeekHigh": 700.0}
    monkeypatch.setattr(yfinance, "Ticker", lambda s: type("T", (), {"info": info if s == "SPY" else {}})())
    raw = market_api._fetch_yfinance_fundamentals("SPY", 5)
    assert raw["category"] == "Large Blend" and raw["dividend_yield_pct"] == 1.03 and raw["sector"] is None
    assert market_api._fetch_yfinance_fundamentals("ZZZZ", 5) is None


def test_fetch_fundamentals_lists_a_symbol_that_failed_as_none(monkeypatch):
    def one(sym, timeout):
        if sym == "BAD":
            raise RuntimeError("yfinance broke")
        return {"pe_ratio": 20.0}

    monkeypatch.setattr(market_api, "_fetch_yfinance_fundamentals", one)
    assert snap.fetch_fundamentals(["AAPL", "BAD"]) == {"AAPL": {"pe_ratio": 20.0}, "BAD": None}


def test_build_fundamentals_cleans_each_entry_and_writes_the_file(tmp_path, monkeypatch):
    def fetch(symbols):
        return {s: (YF_FUND if s == "AAPL" else {"pe_ratio": 20.0}) for s in symbols if s != "MSFT"}

    now = datetime(2026, 12, 19, 3, 0, tzinfo=timezone.utc)
    data, missing = snap.build_fundamentals(fetch, now, "2026-12-17")
    assert "MSFT" in missing and data["fundamentals"]["AAPL"]["pe_ratio"] == 36.59 and data["kind"] == "snapshot"
    quotes, out = tmp_path / "quotes.json", tmp_path / "f.json"
    quotes.write_text('{"as_of": "2026-12-17"}', encoding="utf-8")
    monkeypatch.setattr(snap, "OUT_PATH", quotes)
    assert snap.main(["--fundamentals", "--out", str(out)], fetch=fetch, now=lambda: now) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["as_of"] == "2026-12-17"
