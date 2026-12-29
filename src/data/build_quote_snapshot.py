"""Build the offline quote snapshot, ``mock_market_data/quotes.json``.

One batch yfinance download (free, no API key, no LLM) of the last few daily closes for every
symbol in ``SYMBOLS``, written in the same per-symbol format the live quote path returns
(``price``, ``change``, ``change_pct``, ``volume``, ``trading_day``) plus a ``name`` and ``type``.
The app reads the file in mock mode and as the last fallback, and labels its quotes as an offline
snapshot of real closes, never as live.

Run from the repo root, whenever you want fresher figures (needs network access to Yahoo only):

    python -m src.data.build_quote_snapshot            # writes src/data/mock_market_data/quotes.json
    python -m src.data.build_quote_snapshot --history  # writes history.json: a year of closes for trends
    python -m src.data.build_quote_snapshot --fundamentals   # writes fundamentals.json: sector, P/E, yield
    python -m src.data.build_quote_snapshot --out x.json

Run both to refresh everything: the history stops at the quote file's day, so the two agree.

Only finished days count: before 6 p.m. New York time, today's mid-day prices are ignored and
the snapshot uses the previous closes. Symbols Yahoo doesn't return are listed and left out; the file is only written if at least
``MIN_SHARE`` of the symbols came back, so a network failure never replaces a good snapshot.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

OUT_PATH = Path(__file__).resolve().parent / "mock_market_data" / "quotes.json"
HISTORY_PATH = OUT_PATH.with_name("history.json")
FUNDAMENTALS_PATH = OUT_PATH.with_name("fundamentals.json")
FUNDAMENTALS_WORKERS = 8            # yfinance answers one symbol per request
MIN_SHARE = 0.8                     # write only if at least 80% of the symbols came back
TYPES = ("stock", "etf", "mutual_fund", "bond_etf", "bond_fund", "money_market")
NO_VOLUME_TYPES = {"mutual_fund", "bond_fund", "money_market"}   # priced once a day; no trading volume
MARKET_TZ = ZoneInfo("America/New_York")
SETTLED_AFTER = time(18, 0)         # New York time: closes, and fund prices, are final by then

# (symbol as users type it, name, type). The S&P 100 as of mid-2026, then popular ETFs, mutual
# funds, bond funds, and the other tickers the sample portfolios hold.
SYMBOLS: tuple[tuple[str, str, str], ...] = (
    # --- S&P 100 ---
    ("AAPL", "Apple Inc.", "stock"),
    ("ABBV", "AbbVie Inc.", "stock"),
    ("ABT", "Abbott Laboratories", "stock"),
    ("ACN", "Accenture plc", "stock"),
    ("ADBE", "Adobe Inc.", "stock"),
    ("AIG", "American International Group Inc.", "stock"),
    ("AMD", "Advanced Micro Devices Inc.", "stock"),
    ("AMGN", "Amgen Inc.", "stock"),
    ("AMT", "American Tower Corporation", "stock"),
    ("AMZN", "Amazon.com Inc.", "stock"),
    ("AVGO", "Broadcom Inc.", "stock"),
    ("AXP", "American Express Company", "stock"),
    ("BA", "The Boeing Company", "stock"),
    ("BAC", "Bank of America Corporation", "stock"),
    ("BK", "The Bank of New York Mellon Corporation", "stock"),
    ("BKNG", "Booking Holdings Inc.", "stock"),
    ("BLK", "BlackRock Inc.", "stock"),
    ("BMY", "Bristol-Myers Squibb Company", "stock"),
    ("BRK.B", "Berkshire Hathaway Inc. Class B", "stock"),
    ("C", "Citigroup Inc.", "stock"),
    ("CAT", "Caterpillar Inc.", "stock"),
    ("CHTR", "Charter Communications Inc.", "stock"),
    ("CL", "Colgate-Palmolive Company", "stock"),
    ("CMCSA", "Comcast Corporation", "stock"),
    ("COF", "Capital One Financial Corporation", "stock"),
    ("COP", "ConocoPhillips", "stock"),
    ("COST", "Costco Wholesale Corporation", "stock"),
    ("CRM", "Salesforce Inc.", "stock"),
    ("CSCO", "Cisco Systems Inc.", "stock"),
    ("CVS", "CVS Health Corporation", "stock"),
    ("CVX", "Chevron Corporation", "stock"),
    ("DE", "Deere & Company", "stock"),
    ("DHR", "Danaher Corporation", "stock"),
    ("DIS", "The Walt Disney Company", "stock"),
    ("DUK", "Duke Energy Corporation", "stock"),
    ("EMR", "Emerson Electric Co.", "stock"),
    ("F", "Ford Motor Company", "stock"),
    ("FDX", "FedEx Corporation", "stock"),
    ("GD", "General Dynamics Corporation", "stock"),
    ("GE", "GE Aerospace", "stock"),
    ("GILD", "Gilead Sciences Inc.", "stock"),
    ("GM", "General Motors Company", "stock"),
    ("GOOG", "Alphabet Inc. Class C", "stock"),
    ("GOOGL", "Alphabet Inc. Class A", "stock"),
    ("GS", "The Goldman Sachs Group Inc.", "stock"),
    ("HD", "The Home Depot Inc.", "stock"),
    ("HON", "Honeywell International Inc.", "stock"),
    ("IBM", "International Business Machines Corporation", "stock"),
    ("INTC", "Intel Corporation", "stock"),
    ("INTU", "Intuit Inc.", "stock"),
    ("ISRG", "Intuitive Surgical Inc.", "stock"),
    ("JNJ", "Johnson & Johnson", "stock"),
    ("JPM", "JPMorgan Chase & Co.", "stock"),
    ("KO", "The Coca-Cola Company", "stock"),
    ("LIN", "Linde plc", "stock"),
    ("LLY", "Eli Lilly and Company", "stock"),
    ("LMT", "Lockheed Martin Corporation", "stock"),
    ("LOW", "Lowe's Companies Inc.", "stock"),
    ("MA", "Mastercard Incorporated", "stock"),
    ("MCD", "McDonald's Corporation", "stock"),
    ("MDLZ", "Mondelez International Inc.", "stock"),
    ("MDT", "Medtronic plc", "stock"),
    ("MET", "MetLife Inc.", "stock"),
    ("META", "Meta Platforms Inc.", "stock"),
    ("MMM", "3M Company", "stock"),
    ("MO", "Altria Group Inc.", "stock"),
    ("MRK", "Merck & Co. Inc.", "stock"),
    ("MS", "Morgan Stanley", "stock"),
    ("MSFT", "Microsoft Corporation", "stock"),
    ("NEE", "NextEra Energy Inc.", "stock"),
    ("NFLX", "Netflix Inc.", "stock"),
    ("NKE", "Nike Inc.", "stock"),
    ("NOW", "ServiceNow Inc.", "stock"),
    ("NVDA", "NVIDIA Corporation", "stock"),
    ("ORCL", "Oracle Corporation", "stock"),
    ("PEP", "PepsiCo Inc.", "stock"),
    ("PFE", "Pfizer Inc.", "stock"),
    ("PG", "The Procter & Gamble Company", "stock"),
    ("PLTR", "Palantir Technologies Inc.", "stock"),
    ("PM", "Philip Morris International Inc.", "stock"),
    ("PYPL", "PayPal Holdings Inc.", "stock"),
    ("QCOM", "Qualcomm Incorporated", "stock"),
    ("RTX", "RTX Corporation", "stock"),
    ("SBUX", "Starbucks Corporation", "stock"),
    ("SCHW", "The Charles Schwab Corporation", "stock"),
    ("SO", "The Southern Company", "stock"),
    ("SPG", "Simon Property Group Inc.", "stock"),
    ("T", "AT&T Inc.", "stock"),
    ("TGT", "Target Corporation", "stock"),
    ("TMO", "Thermo Fisher Scientific Inc.", "stock"),
    ("TMUS", "T-Mobile US Inc.", "stock"),
    ("TSLA", "Tesla Inc.", "stock"),
    ("TXN", "Texas Instruments Incorporated", "stock"),
    ("UBER", "Uber Technologies Inc.", "stock"),
    ("UNH", "UnitedHealth Group Incorporated", "stock"),
    ("UNP", "Union Pacific Corporation", "stock"),
    ("UPS", "United Parcel Service Inc.", "stock"),
    ("USB", "U.S. Bancorp", "stock"),
    ("V", "Visa Inc.", "stock"),
    ("VZ", "Verizon Communications Inc.", "stock"),
    ("WFC", "Wells Fargo & Company", "stock"),
    ("WMT", "Walmart Inc.", "stock"),
    ("XOM", "Exxon Mobil Corporation", "stock"),
    # --- other stocks in the sample portfolios ---
    ("COIN", "Coinbase Global Inc.", "stock"),
    ("ENPH", "Enphase Energy Inc.", "stock"),
    ("O", "Realty Income Corporation", "stock"),
    ("PLD", "Prologis Inc.", "stock"),
    # --- ETFs ---
    ("SPY", "SPDR S&P 500 ETF Trust", "etf"),
    ("VOO", "Vanguard S&P 500 ETF", "etf"),
    ("IVV", "iShares Core S&P 500 ETF", "etf"),
    ("VTI", "Vanguard Total Stock Market ETF", "etf"),
    ("QQQ", "Invesco QQQ Trust", "etf"),
    ("DIA", "SPDR Dow Jones Industrial Average ETF Trust", "etf"),
    ("IWM", "iShares Russell 2000 ETF", "etf"),
    ("IJR", "iShares Core S&P Small-Cap ETF", "etf"),
    ("VUG", "Vanguard Growth ETF", "etf"),
    ("VTV", "Vanguard Value ETF", "etf"),
    ("VBR", "Vanguard Small-Cap Value ETF", "etf"),
    ("AVUV", "Avantis U.S. Small Cap Value ETF", "etf"),
    ("SCHD", "Schwab U.S. Dividend Equity ETF", "etf"),
    ("VYM", "Vanguard High Dividend Yield ETF", "etf"),
    ("VIG", "Vanguard Dividend Appreciation ETF", "etf"),
    ("VXUS", "Vanguard Total International Stock ETF", "etf"),
    ("VEA", "Vanguard FTSE Developed Markets ETF", "etf"),
    ("VWO", "Vanguard FTSE Emerging Markets ETF", "etf"),
    ("VT", "Vanguard Total World Stock ETF", "etf"),
    ("EWJ", "iShares MSCI Japan ETF", "etf"),
    ("INDA", "iShares MSCI India ETF", "etf"),
    ("VNQ", "Vanguard Real Estate ETF", "etf"),
    ("XLK", "Technology Select Sector SPDR Fund", "etf"),
    ("XLF", "Financial Select Sector SPDR Fund", "etf"),
    ("XLE", "Energy Select Sector SPDR Fund", "etf"),
    ("XLV", "Health Care Select Sector SPDR Fund", "etf"),
    ("XLI", "Industrial Select Sector SPDR Fund", "etf"),
    ("XLY", "Consumer Discretionary Select Sector SPDR Fund", "etf"),
    ("ESGU", "iShares ESG Aware MSCI USA ETF", "etf"),
    ("SUSA", "iShares MSCI USA ESG Select ETF", "etf"),
    ("ICLN", "iShares Global Clean Energy ETF", "etf"),
    ("ARKK", "ARK Innovation ETF", "etf"),
    ("GLD", "SPDR Gold Shares", "etf"),
    ("IAU", "iShares Gold Trust", "etf"),
    ("IBIT", "iShares Bitcoin Trust ETF", "etf"),
    ("ETHA", "iShares Ethereum Trust ETF", "etf"),
    # --- mutual funds ---
    ("VFIAX", "Vanguard 500 Index Fund Admiral Shares", "mutual_fund"),
    ("FXAIX", "Fidelity 500 Index Fund", "mutual_fund"),
    ("SWPPX", "Schwab S&P 500 Index Fund", "mutual_fund"),
    ("VTSAX", "Vanguard Total Stock Market Index Fund Admiral Shares", "mutual_fund"),
    ("FZROX", "Fidelity ZERO Total Market Index Fund", "mutual_fund"),
    ("VIGAX", "Vanguard Growth Index Fund Admiral Shares", "mutual_fund"),
    ("VTIAX", "Vanguard Total International Stock Index Fund Admiral Shares", "mutual_fund"),
    ("FZILX", "Fidelity ZERO International Index Fund", "mutual_fund"),
    ("AGTHX", "American Funds Growth Fund of America", "mutual_fund"),
    ("FCNTX", "Fidelity Contrafund", "mutual_fund"),
    ("VFIFX", "Vanguard Target Retirement 2050 Fund", "mutual_fund"),
    ("VWELX", "Vanguard Wellington Fund Investor Shares", "mutual_fund"),
    ("VWIAX", "Vanguard Wellesley Income Fund Admiral Shares", "mutual_fund"),
    # --- bond ETFs ---
    ("BND", "Vanguard Total Bond Market ETF", "bond_etf"),
    ("AGG", "iShares Core U.S. Aggregate Bond ETF", "bond_etf"),
    ("BNDX", "Vanguard Total International Bond ETF", "bond_etf"),
    ("TLT", "iShares 20+ Year Treasury Bond ETF", "bond_etf"),
    ("IEF", "iShares 7-10 Year Treasury Bond ETF", "bond_etf"),
    ("SHY", "iShares 1-3 Year Treasury Bond ETF", "bond_etf"),
    ("SGOV", "iShares 0-3 Month Treasury Bond ETF", "bond_etf"),
    ("VGSH", "Vanguard Short-Term Treasury ETF", "bond_etf"),
    ("TIP", "iShares TIPS Bond ETF", "bond_etf"),
    ("VTIP", "Vanguard Short-Term Inflation-Protected Securities ETF", "bond_etf"),
    ("LQD", "iShares iBoxx $ Investment Grade Corporate Bond ETF", "bond_etf"),
    ("VCIT", "Vanguard Intermediate-Term Corporate Bond ETF", "bond_etf"),
    ("HYG", "iShares iBoxx $ High Yield Corporate Bond ETF", "bond_etf"),
    ("MUB", "iShares National Muni Bond ETF", "bond_etf"),
    # --- bond mutual funds ---
    ("VBTLX", "Vanguard Total Bond Market Index Fund Admiral Shares", "bond_fund"),
    ("FXNAX", "Fidelity U.S. Bond Index Fund", "bond_fund"),
    ("PIMIX", "PIMCO Income Fund Institutional Class", "bond_fund"),
    # --- money market funds (priced at about $1.00) ---
    ("VMFXX", "Vanguard Federal Money Market Fund", "money_market"),
    ("SPAXX", "Fidelity Government Money Market Fund", "money_market"),
)


def yahoo_symbol(symbol: str) -> str:
    """Yahoo's spelling of a symbol: a class suffix uses a hyphen (``BRK.B`` -> ``BRK-B``)."""
    return symbol.replace(".", "-")


def last_settled_day(now: datetime) -> date:
    """The latest day whose closing prices are final at ``now``: today in New York once it's past
    ``SETTLED_AFTER``, else yesterday. While the market is open, today's row is a mid-day price."""
    local = now.astimezone(MARKET_TZ)
    return local.date() if local.time() >= SETTLED_AFTER else date.fromordinal(local.date().toordinal() - 1)


def quote_from_closes(rows: list[tuple[date, float, float | None]], kind: str,
                      settled: date | None = None) -> dict | None:
    """The quote figures from ``(day, close, volume)`` rows, oldest first, the way the live
    yfinance path works them out: the last close against the one before it. Rows after
    ``settled`` (an unfinished day) are ignored. None if there aren't two usable closes."""
    rows = [r for r in rows if r[1] is not None and math.isfinite(r[1]) and r[1] > 0
            and (settled is None or r[0] <= settled)]
    if len(rows) < 2:
        return None
    (day, last, volume), prev = rows[-1], rows[-2][1]
    keep_volume = kind not in NO_VOLUME_TYPES and volume is not None and math.isfinite(volume)
    return {
        "price": round(last, 2),
        "change": round(last - prev, 2),
        "change_pct": round((last - prev) / prev * 100, 2),
        "volume": int(volume) if keep_volume else None,
        "trading_day": day.isoformat(),
    }


def fetch_closes(symbols: list[str], timeout: float = 30,
                 period: str = "7d") -> dict[str, list[tuple[date, float, float | None]]]:
    """Daily closes over ``period`` for every symbol (Yahoo spelling), in one batch yfinance download."""
    import yfinance as yf   # slow import; only needed when the snapshot is actually built

    frame = yf.download(symbols, period=period, interval="1d", auto_adjust=False, group_by="ticker",
                        threads=True, progress=False, timeout=timeout)
    out: dict[str, list[tuple[date, float, float | None]]] = {}
    for sym in symbols:
        if frame is None or frame.empty or sym not in frame.columns.get_level_values(0):
            continue
        part = frame[sym].dropna(subset=["Close"])
        out[sym] = [(idx.date(), float(row["Close"]),
                     None if "Volume" not in part or row["Volume"] != row["Volume"] else float(row["Volume"]))
                    for idx, row in part.iterrows()]
    return out


def build_snapshot(fetch: Callable[[list[str]], dict], now: datetime) -> tuple[dict[str, Any], list[str]]:
    """``(snapshot, missing symbols)``. ``fetch`` takes Yahoo symbols and returns their closes."""
    closes = fetch([yahoo_symbol(s) for s, _, _ in SYMBOLS])
    settled = last_settled_day(now)
    quotes: dict[str, dict] = {}
    missing: list[str] = []
    for sym, name, kind in SYMBOLS:
        figures = quote_from_closes(closes.get(yahoo_symbol(sym), []), kind, settled)
        if figures is None:
            missing.append(sym)
            continue
        quotes[sym] = {**figures, "name": name, "type": kind}
    as_of = Counter(q["trading_day"] for q in quotes.values()).most_common(1)[0][0] if quotes else None
    snapshot = {
        "_note": ("Offline snapshot of real daily closes from Yahoo Finance (via yfinance), built by "
                  "src/data/build_quote_snapshot.py. Not live: each figure is as of its trading_day, and the "
                  "app labels these quotes as an offline snapshot. Rerun the script to refresh."),
        "kind": "snapshot",
        "source": "yfinance",
        "as_of": as_of,
        "generated_at": now.isoformat(timespec="seconds"),
        "quotes": dict(sorted(quotes.items())),
    }
    return snapshot, missing


def build_history(fetch: Callable[[list[str]], dict], now: datetime, until: date) -> tuple[dict[str, Any], list[str]]:
    """``(history, missing symbols)``: closes up to ``until``, one list per symbol that lines up with
    ``days``, with null where a symbol has no price."""
    fetched = fetch([yahoo_symbol(s) for s, _, _ in SYMBOLS])
    by_symbol: dict[str, dict[str, float]] = {}
    for sym, _, _ in SYMBOLS:
        rows = {d.isoformat(): round(c, 2) for d, c, _ in fetched.get(yahoo_symbol(sym), [])
                if d <= until and math.isfinite(c) and c > 0}
        if len(rows) >= 2:
            by_symbol[sym] = rows
    days = sorted({d for rows in by_symbol.values() for d in rows})
    history = {
        "_note": ("Offline year of real daily closes from Yahoo Finance (via yfinance), adjusted for splits but not "
                  "dividends, built by src/data/build_quote_snapshot.py --history. Not live."),
        "kind": "snapshot",
        "source": "yfinance",
        "as_of": until.isoformat(),
        "generated_at": now.isoformat(timespec="seconds"),
        "days": days,
        "closes": {sym: [rows.get(d) for d in days] for sym, rows in sorted(by_symbol.items())},
    }
    return history, [s for s, _, _ in SYMBOLS if s not in by_symbol]


def fetch_fundamentals(symbols: list[str]) -> dict[str, dict | None]:
    """yfinance's fundamentals for every symbol (Yahoo spelling), a few requests at a time; None where it failed."""
    from concurrent.futures import ThreadPoolExecutor

    from src.data.market_api import _fetch_yfinance_fundamentals

    def one(sym: str) -> dict | None:
        try:
            return _fetch_yfinance_fundamentals(sym, 30)
        except Exception:   # yfinance can fail in any way; the symbol is listed as missing  # noqa: BLE001
            return None

    with ThreadPoolExecutor(FUNDAMENTALS_WORKERS) as pool:
        return dict(zip(symbols, pool.map(one, symbols)))


def build_fundamentals(fetch: Callable[[list[str]], dict], now: datetime, as_of: str | None) -> tuple[dict[str, Any], list[str]]:
    """``(fundamentals file, missing symbols)``. Each entry is cleaned the way the live path cleans it."""
    from src.data.market_api import _check_fundamentals, _SourceFailed

    fetched = fetch([yahoo_symbol(s) for s, _, _ in SYMBOLS])
    entries: dict[str, dict] = {}
    for sym, name, _ in SYMBOLS:
        try:
            figures = _check_fundamentals(fetched.get(yahoo_symbol(sym)) or {})
        except _SourceFailed:
            continue
        entries[sym] = {**figures, "name": name}
    snapshot = {
        "_note": ("Offline snapshot of sector, P/E, dividend yield and 52-week range from Yahoo Finance (via yfinance), "
                  "built by src/data/build_quote_snapshot.py --fundamentals. Not live; null means not available."),
        "kind": "snapshot",
        "source": "yfinance",
        "as_of": as_of,
        "generated_at": now.isoformat(timespec="seconds"),
        "fundamentals": dict(sorted(entries.items())),
    }
    return snapshot, [s for s, _, _ in SYMBOLS if s not in entries]


def history_json(history: dict[str, Any]) -> str:
    """One line per field and per symbol, so the file stays small and a refresh reads well in a diff."""
    closes = ",\n".join(f"    {json.dumps(s)}: {json.dumps(c, separators=(',', ':'))}" for s, c in history["closes"].items())
    head = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in history.items() if k != "closes")
    return f'{{\n{head},\n  "closes": {{\n{closes}\n  }}\n}}\n'


def main(argv: list[str] | None = None, fetch: Callable[[list[str]], dict] = fetch_closes,
         now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    parser = argparse.ArgumentParser(description="Build the offline quote snapshot.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="where to write the JSON file")
    parser.add_argument("--history", action="store_true", help="build the year of daily closes instead")
    parser.add_argument("--fundamentals", action="store_true", help="build sector, P/E, yield and 52-week range instead")
    args = parser.parse_args(argv)

    if args.history:
        if args.out == OUT_PATH:
            args.out = HISTORY_PATH
        if fetch is fetch_closes:
            fetch = lambda symbols: fetch_closes(symbols, timeout=60, period="1y")  # noqa: E731
        until = date.fromisoformat(json.loads(OUT_PATH.read_text(encoding="utf-8"))["as_of"])
        snapshot, missing = build_history(fetch, now(), until)
        got, text = len(snapshot["closes"]), history_json(snapshot)
    elif args.fundamentals:
        if args.out == OUT_PATH:
            args.out = FUNDAMENTALS_PATH
        if fetch is fetch_closes:
            fetch = fetch_fundamentals
        as_of = date.fromisoformat(json.loads(OUT_PATH.read_text(encoding="utf-8"))["as_of"]).isoformat()
        snapshot, missing = build_fundamentals(fetch, now(), as_of)
        got, text = len(snapshot["fundamentals"]), json.dumps(snapshot, indent=2) + "\n"
    else:
        snapshot, missing = build_snapshot(fetch, now())
        got, text = len(snapshot["quotes"]), json.dumps(snapshot, indent=2) + "\n"
    print(f"{got} of {len(SYMBOLS)} symbols, as of {snapshot['as_of']}")
    if missing:
        print("Not returned by Yahoo, left out: " + ", ".join(missing))
    if got < MIN_SHARE * len(SYMBOLS):
        print(f"Too few symbols came back (under {MIN_SHARE:.0%}); {args.out} was not changed.", file=sys.stderr)
        return 1
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
