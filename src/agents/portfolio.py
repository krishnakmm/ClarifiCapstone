"""Portfolio Analysis specialist agent.

Loads a portfolio (a sample from ``src/data/sample_portfolios/``, a CSV or JSON upload, or rows
entered by hand) and checks every row. Every figure comes from ``src/utils/calculators.py``; the
agents here only explain them. ``PortfolioAgent`` answers Chat with template wording, so it
works with no keys; ``PortfolioAnalyst`` is the Portfolio tab's "Explain my portfolio", worded by
the LLM. Holdings are never logged.

Portfolio dict (``AgentState["portfolio"]``)::

    {"name": str, "source": "sample" | "upload" | "manual", "risk_profile": str,
     "holdings": [{"ticker", "name", "quantity", "price", "value", "asset_class", "asset_type",
                   "sector", "expense_ratio_pct"}, ...]}
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.core.base_agent import BaseAgent, education_rules, get_llm, has_only_known_numbers, llm_errors, question_for
from src.core.config import Settings, get_settings
from src.core.disclaimers import GENERAL_DISCLAIMER
from src.core.logger import log_event
from src.core.state import AgentState
from src.data import market_api
from src.utils import calculators as calc

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_portfolios"

ASSET_CLASSES = ("us_equity", "intl_equity", "bond", "real_estate", "cash", "other")
ASSET_TYPES = ("stock", "fund", "cash")
SECTORS = (   # the 11 GICS sectors, "Technology" for Information Technology
    "Technology", "Communication Services", "Consumer Discretionary", "Consumer Staples", "Health Care",
    "Financials", "Energy", "Industrials", "Materials", "Utilities", "Real Estate",
)
COLUMNS = ("ticker", "quantity", "price", "asset_class", "asset_type", "sector", "name", "expense_ratio_pct")
REQUIRED = ("ticker", "quantity", "price", "asset_class", "asset_type")

ASSET_CLASS_LABELS = {
    "us_equity": "US stocks", "intl_equity": "International stocks", "bond": "Bonds",
    "real_estate": "Real estate", "cash": "Cash", "other": "Other",
}
ASSET_TYPE_LABELS = {"stock": "Individual stocks", "fund": "Funds (ETFs and mutual funds)", "cash": "Cash"}

TEMPLATE_CSV = (
    "ticker,quantity,price,asset_class,asset_type,sector,name,expense_ratio_pct\n"
    "VTI,10,320.00,us_equity,fund,,Vanguard Total Stock Market ETF,0.03\n"
    "AAPL,5,230.00,us_equity,stock,Technology,Apple Inc.,\n"
    "VMFXX,1000,1.00,cash,cash,,Vanguard Federal Money Market Fund,0.11\n"
)

_TICKER_RE = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,9}")
_SECTOR_BY_KEY = {s.lower(): s for s in SECTORS}
_SAMPLE_TITLES = {"green_future_esg": "Green Future (ESG)"}
_SMALL_WORDS = {"and", "or", "of", "the", "a", "in"}
MAX_NAME_CHARS = 100
MAX_EXPENSE_RATIO_PCT = 10.0
MAX_PROBLEMS = 20


@dataclass(frozen=True)
class Problem:
    """One thing wrong with a portfolio: where (row and column, when known) and what."""

    message: str
    row: int | None = None
    column: str | None = None

    def __str__(self) -> str:
        where = ", ".join(p for p in (f"row {self.row}" if self.row else "", f"column `{self.column}`" if self.column else "") if p)
        return f"{where}: {self.message}" if where else self.message


class PortfolioError(ValueError):
    """The portfolio can't be used; ``problems`` says why, row by row."""

    def __init__(self, problems: list[Problem]):
        self.problems = problems[:MAX_PROBLEMS]
        self.more = max(0, len(problems) - MAX_PROBLEMS)
        super().__init__("; ".join(str(p) for p in self.problems))


# --------------------------------------------------------------------------- reading and checking


def _number(raw: Any) -> float | None:
    """A finite number from a cell, or None. Text is parsed as a number only, never evaluated."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        text = str(raw).strip().replace(",", "").lstrip("$")
        try:
            value = float(text)
        except ValueError:
            return None
    return value if math.isfinite(value) else None


def is_blank(raw: Any) -> bool:
    """An empty cell: None, NaN or only spaces."""
    return raw is None or (isinstance(raw, float) and math.isnan(raw)) or str(raw).strip() == ""


def _check_row(raw: Mapping[str, Any], row: int, problems: list[Problem]) -> dict | None:
    found = len(problems)
    cell = {k: raw.get(k) for k in COLUMNS}
    for column in REQUIRED:
        if is_blank(cell[column]):
            problems.append(Problem("is empty", row, column))
    if len(problems) > found:
        return None

    ticker = str(cell["ticker"]).strip().upper()
    if not _TICKER_RE.fullmatch(ticker):
        problems.append(Problem(f"{str(cell['ticker'])[:20]!r} isn't a ticker (letters, digits, '.' or '-', up to 10)", row, "ticker"))
    quantity = _number(cell["quantity"])
    if quantity is None:
        problems.append(Problem(f"{str(cell['quantity'])[:20]!r} isn't a number", row, "quantity"))
    elif quantity <= 0:
        problems.append(Problem("must be above 0", row, "quantity"))
    price = _number(cell["price"])
    if price is None:
        problems.append(Problem(f"{str(cell['price'])[:20]!r} isn't a number", row, "price"))
    elif price < 0:
        problems.append(Problem("can't be negative", row, "price"))
    asset_class = str(cell["asset_class"]).strip().lower()
    if asset_class not in ASSET_CLASSES:
        problems.append(Problem(f"must be one of {', '.join(ASSET_CLASSES)}", row, "asset_class"))
    asset_type = str(cell["asset_type"]).strip().lower()
    if asset_type not in ASSET_TYPES:
        problems.append(Problem(f"must be one of {', '.join(ASSET_TYPES)}", row, "asset_type"))
    sector = ""
    if not is_blank(cell["sector"]):
        sector = _SECTOR_BY_KEY.get(str(cell["sector"]).strip().lower(), "")
        if not sector:
            problems.append(Problem(f"must be blank or one of: {', '.join(SECTORS)}", row, "sector"))
    expense: float | None = None
    if not is_blank(cell["expense_ratio_pct"]):
        expense = _number(cell["expense_ratio_pct"])
        if expense is None or not 0 <= expense <= MAX_EXPENSE_RATIO_PCT:
            problems.append(Problem(f"must be a percentage from 0 to {MAX_EXPENSE_RATIO_PCT:g} (0.03 means 0.03%)", row, "expense_ratio_pct"))
    if len(problems) > found:
        return None
    name = "" if is_blank(cell["name"]) else " ".join(str(cell["name"]).split())[:MAX_NAME_CHARS]
    return {
        "ticker": ticker, "name": name or ticker, "quantity": quantity, "price": price,
        "value": quantity * price, "asset_class": asset_class, "asset_type": asset_type,
        "sector": sector, "expense_ratio_pct": expense, "_row": row,
    }


def check_holdings(rows: Iterable[Mapping[str, Any]], *, first_row: int = 1, max_rows: int | None = None) -> list[dict]:
    """Check and normalize holdings (keys as in ``COLUMNS``; extra keys ignored). Rows count from
    ``first_row`` in messages. Duplicate tickers are merged when they agree on everything but quantity.
    Raises ``PortfolioError`` listing every problem."""
    rows = list(rows)
    limit = max_rows or get_settings().portfolio_max_rows
    if not rows:
        raise PortfolioError([Problem("there are no holdings")])
    if len(rows) > limit:
        raise PortfolioError([Problem(f"there are {len(rows)} holdings; the most allowed is {limit}")])
    problems: list[Problem] = []
    merged: dict[str, dict] = {}
    for i, raw in enumerate(rows):
        row = first_row + i
        holding = _check_row({str(k).strip().lower(): v for k, v in raw.items() if k is not None}, row, problems)
        if holding is None:
            continue
        first = merged.get(holding["ticker"])
        if first is None:
            merged[holding["ticker"]] = holding
            continue
        clash = [c for c in ("price", "asset_class", "asset_type", "sector") if first[c] != holding[c]]
        if clash:
            problems.append(Problem(f"{holding['ticker']} is also on row {first['_row']} with a different {clash[0]}", row, clash[0]))
            continue
        first["quantity"] += holding["quantity"]
        first["value"] = first["quantity"] * first["price"]
    if problems:
        raise PortfolioError(problems)
    holdings = [{k: v for k, v in h.items() if k != "_row"} for h in merged.values()]
    if calc.portfolio_value(holdings) <= 0:
        raise PortfolioError([Problem("the total value is $0; at least one price must be above 0")])
    return holdings


def make_portfolio(holdings: list[dict], name: str, source: str) -> dict:
    """The portfolio dict the app and agents share, with its risk profile worked out."""
    return {"name": name, "source": source, "holdings": holdings, "risk_profile": calc.risk_profile(holdings)}


def parse_portfolio(data: bytes, filename: str, *, settings: Settings | None = None, source: str = "upload") -> dict:
    """A portfolio from CSV or JSON bytes (a JSON list of objects with the same fields).
    Raises ``PortfolioError`` naming the row and column of each problem."""
    s = settings or get_settings()
    limit = s.portfolio_max_upload_kb * 1024
    if len(data) > limit:
        raise PortfolioError([Problem(f"the file is {len(data) / 1024:,.0f} KB; the largest allowed is {s.portfolio_max_upload_kb:,} KB")])
    suffix = Path(filename).suffix.lower()
    if suffix not in (".csv", ".json"):
        raise PortfolioError([Problem("the file must be a .csv or .json file")])
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise PortfolioError([Problem("the file isn't UTF-8 text; save it as CSV (UTF-8) and try again")]) from None
    if suffix == ".json":
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PortfolioError([Problem(f"the JSON can't be read (line {exc.lineno}): {exc.msg}")]) from None
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise PortfolioError([Problem("the JSON must be a list of holdings, each an object with the portfolio columns")])
        first_row = 1
    else:
        reader = csv.DictReader(io.StringIO(text))
        header = [h.strip().lower() for h in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED if c not in header]
        if missing:
            raise PortfolioError([Problem(f"missing column{'s' if len(missing) > 1 else ''}: {', '.join(missing)}", 1)])
        try:
            rows = list(reader)
        except csv.Error as exc:
            raise PortfolioError([Problem(f"the CSV can't be read: {exc}")]) from None
        first_row = 2   # spreadsheet numbering: the header is row 1
    holdings = check_holdings(rows, first_row=first_row, max_rows=s.portfolio_max_rows)
    portfolio = make_portfolio(holdings, Path(filename).stem.replace("_", " ").strip() or "Uploaded portfolio", source)
    log_event("portfolio_loaded", source=source, holdings_count=len(holdings))   # counts only, never holdings
    return portfolio


# --------------------------------------------------------------------------- samples


def sample_title(stem: str) -> str:
    if stem in _SAMPLE_TITLES:
        return _SAMPLE_TITLES[stem]
    words = stem.replace("_", " ").split()
    return " ".join(w if i and w in _SMALL_WORDS else w.capitalize() for i, w in enumerate(words))


def sample_portfolios() -> dict[str, str]:
    """Sample file stems and their titles, alphabetical by title."""
    stems = [p.stem for p in SAMPLES_DIR.glob("*.csv")]
    return dict(sorted(((s, sample_title(s)) for s in stems), key=lambda kv: kv[1]))


def sample_bytes(stem: str) -> bytes:
    if stem not in sample_portfolios():
        raise KeyError(f"no sample portfolio named {stem!r}")
    return (SAMPLES_DIR / f"{stem}.csv").read_bytes()


def load_sample(stem: str) -> dict:
    portfolio = parse_portfolio(sample_bytes(stem), f"{stem}.csv", source="sample")
    portfolio["name"] = sample_title(stem)
    return portfolio


# --------------------------------------------------------------------------- analysis


def analyze_portfolio(portfolio: Mapping[str, Any], settings: Settings | None = None) -> dict:
    """Every metric the Portfolio tab and the chat answer show, plus plain-language explanations.
    Raises ``ValueError`` for a portfolio with no value."""
    s = settings or get_settings()
    analysis = calc.portfolio_metrics(portfolio["holdings"], s.portfolio_sector_concentration_pct)
    analysis["insights"] = _insights(analysis)
    return analysis


def score_band(score: float) -> str:
    return "high" if score >= 70 else "middling" if score >= 40 else "low"


def _insights(a: Mapping[str, Any]) -> list[str]:
    """Educational explanations of the numbers: what they mean, never what to buy or sell."""
    classes = [ASSET_CLASS_LABELS[c] for c in a["allocation"]]
    score = a["diversification_score"]
    band = score_band(score)
    out = [
        f"**Diversification score {score:.0f}/100** (a teaching heuristic; {band}). Your money is in "
        f"{len(classes)} asset class{'es' if len(classes) != 1 else ''}: {', '.join(classes)}. The score rises when "
        "money is spread across asset classes, and falls when single stocks make up a large share.",
        f"**Risk profile: {a['risk_profile']}.** About {a['equity_pct']:.0f}% is in stocks and stock funds (US and "
        "international). ClariFi calls under 40% conservative, 40–70% balanced and over 70% growth; more in stocks "
        "usually means bigger swings in value along the way.",
    ]
    exp = a["expense"]
    if not any(h_type == "fund" for h_type in a["by_type"]):
        out.append("**No fund fees:** individual stocks and cash have no expense ratio (trading costs aside).")
    elif exp["pct"] is not None:
        line = (f"**Weighted expense ratio {exp['pct']:.2f}%**: funds' yearly fees work out to about "
                f"${exp['pct'] * 100:,.0f} a year for every $10,000 invested.")
        if exp["coverage_pct"] < 99.95:
            line += f" This covers {exp['coverage_pct']:.0f}% of the portfolio; funds with no ratio given are left out."
        out.append(line)
    sec = a["sectors"]
    for sector in sec["flagged"]:
        out.append(
            f"**Sector concentration: {sector} is {sec['by_sector'][sector]:.0f}% of your stock holdings**, above the "
            f"{a['sector_threshold_pct']:g}% this coach points out. When one industry makes up much of a portfolio, news "
            "that hits that industry moves much of the money at once; spreading across sectors is one way investors "
            "reduce that risk."
        )
    if sec["by_sector"] and sec["known_pct"] < 99.95:
        out.append(
            f"Broad funds hold {100 - sec['known_pct']:.0f}% of your stock holdings. Their own sector mix isn't counted "
            "here, so a fund that leans on one sector (QQQ, for example, is about half technology) can hide some concentration."
        )
    flags = a.get("flags") or {"stocks": [], "funds": []}
    for stock in flags["stocks"]:
        out.append(
            f"**Single stock above {calc.SINGLE_STOCK_FLAG_PCT:g}%: {stock['ticker']} is {stock['pct']:.0f}% of the portfolio.** "
            "One company can fall sharply on its own news, even when the market doesn't, and with this much in one stock "
            "that fall shows directly in the whole portfolio. A fund spreads the same money over many companies."
        )
    big = a["largest"]
    if big["asset_type"] == "stock" and 10 <= big["pct"] and not flags["stocks"]:
        out.append(
            f"**Largest holding: {big['ticker']}, {big['pct']:.0f}% of the portfolio.** A single company's ups and downs "
            "affect this share directly, which is why a large single-stock position adds risk."
        )
    for fund in flags["funds"]:
        er = fund["expense_ratio_pct"]
        out.append(
            f"**Fund fee above {calc.HIGH_EXPENSE_FLAG_PCT:g}%: {fund['ticker']} charges {er:.2f}% a year**, about "
            f"${er * 100:,.0f} for every $10,000 invested, taken every year whether the fund rises or falls. Over decades, "
            "fees compound like returns do, so funds that do similar things are often compared on cost."
        )
    return out


# --------------------------------------------------------------------------- deeper metrics

RISK_FREE_RATE = 0.03      # a year; roughly what a safe Treasury bill has paid, used for the Sharpe ratio
RISK_WORKERS = 5
BENCHMARK = "SPY"          # what the risk figures are set beside: a yardstick for an all-stock mix, not a target
BENCHMARK_NAME = "S&P 500 fund (SPY)"
OWN_NAME = "This portfolio"
PROFILE_SAMPLES = ("conservative", "balanced", "growth")   # sample portfolios shown as illustrations, not targets
RISK_QUESTION_RE = re.compile(r"\bvolatil\w*|\bsharpe\b|risk[- ]adjusted|\bswing|\bbumpy\b|\bups and downs\b", re.I)


def _priced(holding: Mapping[str, Any]) -> bool:
    """Whether a holding's price moves with the market: cash and money-market funds don't."""
    return holding["asset_type"] != "cash" and holding["asset_class"] != "cash"


def _within(history: tuple[list[str], list[float]], period: Mapping[str, Any]) -> tuple[list[str], list[float]]:
    """The part of a (days, closes) history between the period's first and last day."""
    pairs = [(d, c) for d, c in zip(*history) if period["start_day"] <= d <= period["end_day"]]
    return [d for d, _ in pairs], [c for _, c in pairs]


def _over_period(growth: tuple[list[str], list[float]] | None) -> dict:
    """The change and the largest drop of a run of daily values, as percentages (None when there are no values)."""
    trend = growth and calc.price_trend(*growth, 366)
    return {"change_pct": trend["change_pct"] if trend else None, "largest_drop_pct": trend["largest_drop_pct"] if trend else None}


def _benchmark(growth: tuple[list[str], list[float]], months: list[str]) -> dict | None:
    """The same figures for ``BENCHMARK``, from its daily prices over the portfolio's period. None when they don't
    cover every one of the portfolio's ``months``, as the two wouldn't compare."""
    result = calc.portfolio_monthly_returns({BENCHMARK: growth}, {BENCHMARK: 1})
    vol = calc.volatility(result["returns"]) if result and result["months"] == months else None
    if vol is None:
        return None
    return {"volatility_pct": vol * 100, "sharpe": calc.sharpe_ratio(result["returns"], RISK_FREE_RATE),
            **_over_period(growth)}


def risk_figures(portfolio: Mapping[str, Any]) -> dict:
    """Volatility, the Sharpe ratio, the change and the largest drop over a year, with the portfolio held at its
    current weights, beside the same figures for ``BENCHMARK``.

    Prices come from ``market_api.get_history`` for each holding (tickers only), cash counts at a 0% return,
    and holdings without prices are left out and the rest re-weighted. Returns ``{"volatility_pct", "sharpe",
    "change_pct", "largest_drop_pct", "months", "start_day", "end_day", "coverage_pct", "missing", "risk_free_pct",
    "benchmark", "comparison"}``. The figures are None when there aren't two months of returns. ``benchmark`` holds
    the first four for ``BENCHMARK`` and ``comparison`` both growth lines (``calc.rebased_comparison``), or None."""
    holdings = portfolio["holdings"]
    weights = {h["ticker"]: calc.holding_value(h) for h in holdings if _priced(h)}
    steady = {h["ticker"]: calc.holding_value(h) for h in holdings if not _priced(h)}

    def one(ticker: str) -> tuple[str, Any]:
        try:
            history = market_api.get_history(ticker, holding=True)
        except market_api.MarketDataError:
            return ticker, None
        return ticker, (history["days"], history["closes"])

    with ThreadPoolExecutor(RISK_WORKERS) as pool:
        found = dict(pool.map(one, sorted({*weights, BENCHMARK})))
    histories = {t: h for t, h in found.items() if h and t in weights}
    result = calc.portfolio_monthly_returns(histories, weights, steady) if histories or steady else None
    returns = result["returns"] if result else []
    vol, sharpe = calc.volatility(returns), calc.sharpe_ratio(returns, RISK_FREE_RATE)
    growth = benchmark = comparison = None
    if vol is not None:
        growth = calc.portfolio_growth({t: _within(h, result) for t, h in histories.items()}, weights, steady)
        market = _within(found[BENCHMARK] or ([], []), result)
        benchmark = _benchmark(market, result["months"])
        if growth and benchmark:
            comparison = calc.rebased_comparison({OWN_NAME: growth, BENCHMARK_NAME: market}, 366)
    return {
        "volatility_pct": None if vol is None else vol * 100, "sharpe": sharpe, "months": len(returns),
        **_over_period(growth), "benchmark": benchmark, "comparison": comparison,
        "start_day": result and result["start_day"], "end_day": result and result["end_day"],
        "coverage_pct": result["coverage_pct"] if result else 0.0,
        "missing": sorted(t for t in weights if t not in histories), "risk_free_pct": RISK_FREE_RATE * 100,
    }


def risk_explanations(r: Mapping[str, Any]) -> list[str]:
    """Each figure in plain words, with what it assumes."""
    if r["volatility_pct"] is None:
        return ["**Volatility and Sharpe ratio: not available.** ClariFi needs at least two months of prices for the "
                "holdings to work them out."]
    period = f"{r['months']} monthly returns, {r['start_day']} to {r['end_day']}"
    out = [
        f"**Volatility {r['volatility_pct']:.1f}% a year** ({period}). It measures how far the monthly returns swung "
        "around their average, scaled to a year. A higher figure means a bumpier ride; it says nothing about which way "
        "prices go next.",
    ]
    if r["sharpe"] is not None:
        out.append(
            f"**Sharpe ratio {r['sharpe']:.2f}** (same period). The return above a {r['risk_free_pct']:g}% safe rate, for "
            "each unit of volatility: it compares how much return came with how much swing. A negative figure means the "
            "portfolio earned less than the safe rate over this period. One year is a short window, so it can change a lot."
        )
    if r["largest_drop_pct"] is not None:
        out.append(f"**Largest drop {r['largest_drop_pct']:.1f}%** (same period). The biggest fall from a high to a later "
                   "low, day by day. It shows how far down the portfolio would have gone at its worst point.")
    b = r["benchmark"]
    if b and r["change_pct"] is not None:
        out.append(
            f"**Beside an {BENCHMARK_NAME}:** the portfolio changed {r['change_pct']:+.1f}% against {b['change_pct']:+.1f}% for "
            f"the fund, with volatility of {r['volatility_pct']:.1f}% against {b['volatility_pct']:.1f}% and a largest drop of "
            f"{r['largest_drop_pct']:.1f}% against {b['largest_drop_pct']:.1f}%. The fund follows 500 large U.S. companies, so it's a "
            "yardstick for an all-stock mix, not a target. A mix with bonds or cash usually swings less, and often grows more slowly too."
        )
    elif not b:
        out.append(f"**Comparison with an {BENCHMARK_NAME}: not available.** ClariFi couldn't find its prices for this period.")
    notes = ("Assumes the portfolio was held at today's weights all year, with cash earning 0% and dividends left out "
             "(the prices are closing prices).")
    if r["coverage_pct"] < 99.95:
        notes += (f" Covers {r['coverage_pct']:.0f}% of the portfolio: no prices were found for "
                  f"{', '.join(r['missing'])}, so the rest was re-weighted.")
    out.append(notes)
    return out


def risk_facts(r: Mapping[str, Any]) -> str:
    """The risk figures for the LLM: ratios and dates only."""
    if r["volatility_pct"] is None:
        return "- Volatility and Sharpe ratio: not available (fewer than two months of prices)"
    sharpe = "not available" if r["sharpe"] is None else f"{r['sharpe']:.2f}"
    facts = (f"- Volatility: {r['volatility_pct']:.1f}% a year, from {r['months']} monthly returns, {r['start_day']} to "
             f"{r['end_day']}\n- Sharpe ratio: {sharpe}, using a {r['risk_free_pct']:g}% safe rate")
    b = r["benchmark"]
    for label, key in (("Change over the period", "change_pct"), ("Largest drop", "largest_drop_pct"), ("Volatility", "volatility_pct")):
        if r[key] is not None and (b or key != "volatility_pct"):
            facts += f"\n- {label}: {r[key]:.1f}%" + (f" for the portfolio, {b[key]:.1f}% for an {BENCHMARK_NAME}" if b else "")
    return facts


def profile_comparison(a: Mapping[str, Any]) -> list[dict]:
    """The portfolio's asset-class mix beside the conservative, balanced and growth sample portfolios: one row per
    asset class, ``{"asset_class", "yours", <sample title>: pct, ...}``. Samples are illustrations, not targets."""
    samples = {sample_title(s): calc.allocation(load_sample(s)["holdings"]) for s in PROFILE_SAMPLES}
    classes = [c for c in ASSET_CLASSES if c in a["allocation"] or any(c in m for m in samples.values())]
    return [{"asset_class": ASSET_CLASS_LABELS[c], "yours": a["allocation"].get(c, 0.0),
             **{title: mix.get(c, 0.0) for title, mix in samples.items()}} for c in classes]


def refresh_prices(portfolio: Mapping[str, Any]) -> dict:
    """The portfolio valued at current quotes (``market_api.get_quote``, tickers only). Each holding gets
    ``price_source``: "quote" with ``quote_day`` and ``quote_label``, or "file" when it kept the price it was loaded
    with (cash, or no quote). ``file_price`` keeps the loaded price."""
    from src.agents.market import source_label   # the market agent's wording for where a quote came from

    def one(holding: Mapping[str, Any]) -> dict:
        h = {**holding, "file_price": holding.get("file_price", holding["price"]), "price_source": "file"}
        if not _priced(holding):
            return h
        try:
            quote = market_api.get_quote(holding["ticker"], holding=True)
        except market_api.MarketDataError:
            return h
        h.update(price=quote["price"], value=float(holding["quantity"]) * quote["price"], price_source="quote",
                 quote_day=quote["trading_day"], quote_label=source_label(quote))
        return h

    with ThreadPoolExecutor(RISK_WORKERS) as pool:
        holdings = list(pool.map(one, portfolio["holdings"]))
    log_event("portfolio_prices_refreshed", holdings_count=len(holdings),
              quoted=sum(h["price_source"] == "quote" for h in holdings))   # counts only, never holdings
    return {**portfolio, "holdings": holdings, "risk_profile": calc.risk_profile(holdings),
            "priced_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def format_analysis(portfolio: Mapping[str, Any], a: Mapping[str, Any]) -> str:
    """The analysis as a chat answer."""
    sample_note = " The prices in sample portfolios are illustrative, not live quotes." if portfolio.get("source") == "sample" else ""
    lines = [
        f"Here's what the numbers say about **{portfolio.get('name', 'your portfolio')}** "
        f"({a['holdings_count']} holding{'s' if a['holdings_count'] != 1 else ''}, total value **${a['total_value']:,.2f}**).{sample_note}",
        "",
        *[f"- {i}" for i in a["insights"]],
        "",
        "These figures describe the portfolio; they aren't a recommendation to buy or sell anything.",
    ]
    return "\n".join(lines)


NO_PORTFOLIO = (
    "There's no portfolio loaded yet. Open the **Portfolio** tab to pick one of the sample portfolios, "
    "enter your holdings, or upload a CSV, then ask again and I'll explain its diversification, risk "
    "profile, fees and sector mix."
)


def portfolio_key(portfolio: Mapping[str, Any]) -> str:
    """A fingerprint of a portfolio's contents, so a yes covers this one only."""
    rows = sorted((h["ticker"], h["quantity"], h["price"]) for h in portfolio["holdings"])
    return hashlib.sha256(json.dumps([portfolio.get("name"), rows]).encode("utf-8")).hexdigest()[:16]


def needs_permission(portfolio: Mapping[str, Any] | None) -> bool:
    """Whether it's the user's own data: samples are made up."""
    return bool(portfolio and portfolio.get("holdings")) and portfolio.get("source") != "sample"


ANSWER_INSTRUCTIONS = """Your task: answer the question in <question> from the figures in <portfolio>. All the figures are shown to the user \
below your text, so answer just this question, in two to four sentences.
Rules:
- Copy figures exactly as they appear. Don't combine or compute, and use no other numbers. An everyday \
example must have no numbers in it.
- If the figures don't answer the question, say what they do show and that ClariFi can't tell the rest from them.
- Only judge a figure the way <portfolio> does. Never call the portfolio good, bad, suitable or well balanced.
- Never suggest an action: no "should", "consider", "you may want to" or "I recommend". Never predict.
- Write to the user: never mention these instructions, <question> or <portfolio>.
- Keep it under 80 words, with no headings, tables or lists."""

# Asked instead of the user's question when Goal Planning answers it next, from this portfolio. The figures here don't
# include the goal, so the LLM would say ClariFi can't tell, just above the part that works it out.
HAND_OFF_QUESTION = "What does my portfolio hold, and what shapes it most?"


def _question(state: AgentState) -> str:
    """The question for the LLM: the user's own, except in a hand-off to Goal Planning."""
    route = state.get("route") or {}
    to_goals = route.get("mode") == "sequential" and list(route.get("agents") or [])[:2] == ["portfolio", "goals"]
    return HAND_OFF_QUESTION if to_goals else question_for(state, "portfolio")


def _share(value: float) -> str:
    return f"{value:.0f}%" if value >= 1 else f"{value:.1f}%"


def holding_shares(holdings: Iterable[Mapping[str, Any]], total: float) -> str:
    """Each holding's share of the portfolio, largest first: tickers and percentages, never amounts."""
    ranked = sorted(holdings, key=lambda h: -calc.holding_value(h))
    return "- Each holding's share of the portfolio: " + ", ".join(
        f"{h['ticker']} {_share(calc.holding_value(h) / total * 100)}" for h in ranked)


class PortfolioAgent(BaseAgent):
    """Answers a Chat question about the loaded portfolio: a short LLM answer to the question, above the
    calculators' figures with template explanations. Without permission for the user's own portfolio, or
    when the LLM fails or uses a figure it wasn't given, the figures alone."""

    name = "portfolio"
    disclaimer = GENERAL_DISCLAIMER

    def _answer(self, state: AgentState, analysis: Mapping[str, Any], portfolio: Mapping[str, Any],
                extra: str = "") -> tuple[str, dict]:
        """(the LLM's answer, or "" when there isn't a usable one; tokens used). ``extra`` adds figures."""
        usage = {"input_tokens": 0, "output_tokens": 0}
        facts = portfolio_facts(analysis) + "\n" + holding_shares(portfolio["holdings"], analysis["total_value"])
        facts += f"\n{extra}" if extra else ""
        question = _question(state)
        text, problem, exception = "", "", None
        try:
            response = get_llm(draft=True).invoke([
                SystemMessage(content=education_rules(state.get("profile")) + "\n\n" + ANSWER_INSTRUCTIONS),
                HumanMessage(content=f"<question>\n{question}\n</question>\n\n<portfolio>\n{facts}\n</portfolio>"),
            ])
        except llm_errors() as exc:
            problem, exception = "llm_unavailable", type(exc).__name__
        else:
            text = response.content.strip() if isinstance(response.content, str) else ""
            meta = getattr(response, "usage_metadata", None) or {}
            usage = {k: int(meta.get(k, 0)) for k in usage}
            # The user's own numbers may be repeated back; any other number must be one of the figures.
            grounded = has_only_known_numbers(text, f"{facts}\n{question}")
            problem = "llm_bad_output" if not text else "" if grounded else "llm_ungrounded_figure"
        if problem:
            log_event("agent_llm_fallback", level="WARNING", agent=self.name, error=problem, exception=exception)
            return "", usage
        return text, usage

    def handle(self, state: AgentState) -> dict:
        portfolio = state.get("portfolio")
        if not portfolio or not portfolio.get("holdings"):
            return {"content": NO_PORTFOLIO, "data": {"needs_portfolio": True}}
        try:
            analysis = analyze_portfolio(portfolio)
        except (KeyError, TypeError, ValueError) as exc:
            log_event("portfolio_invalid", level="WARNING", agent=self.name, error="portfolio_invalid",
                      exception=type(exc).__name__)
            return {
                "content": "I couldn't read the loaded portfolio. Load it again on the **Portfolio** tab and ask again.",
                "error": "portfolio_invalid",
            }
        data = {k: v for k, v in analysis.items() if k != "insights"}
        content, usage = format_analysis(portfolio, analysis), {"input_tokens": 0, "output_tokens": 0}
        tools = [{"name": "portfolio_calculators", "ok": True, "cache_status": "n/a", "latency_ms": 0}]
        extra = ""
        if RISK_QUESTION_RE.search(question_for(state, self.name)):   # a year of prices, tickers only
            risk = risk_figures(portfolio)
            data["risk"] = {k: v for k, v in risk.items() if k != "comparison"}   # a year of values the chat has no use for
            extra = risk_facts(risk)
            content += "\n\n**Past ups and downs**\n" + "\n".join(f"- {line}" for line in risk_explanations(risk))
            tools.append({"name": "get_history", "ok": risk["volatility_pct"] is not None, "cache_status": "n/a", "latency_ms": 0})
        allowed = not needs_permission(portfolio) or state.get("portfolio_ok") == portfolio_key(portfolio)
        text, usage = self._answer(state, analysis, portfolio, extra) if allowed else ("", usage)
        return {
            "content": f"{text}\n\n{content}" if text else content,
            "usage": usage,
            "data": {"portfolio_name": portfolio.get("name"), "source": portfolio.get("source"), **data,
                     "explanation": "llm" if text else "none"},
            "tools_called": tools,
        }

# --------------------------------------------------------------------------- the tab's explanation

EXPLAIN_INSTRUCTIONS = """\
Your task: explain what the figures in <portfolio> mean together. The user already sees each figure with a \
short definition above your text, so connect them instead of listing them.
Write two short paragraphs. Start each with its bold label, exactly as written here:
- **The big picture:** what kind of mix this is, and how it would tend to behave when markets rise or fall.
- **What shapes it most:** the one or two figures that matter most here, and why.
Rules:
- Copy figures exactly as they appear. Don't combine or compute, and use no other numbers. An everyday \
example must have no numbers in it.
- Only judge a figure the way <portfolio> does. Never call the portfolio good, bad, suitable or well balanced, and don't bring \
up the user's comfort with risk: the app covers that below your text.
- Never suggest an action: no "should", "consider", "you may want to" or "I recommend". Never predict.
- Write to the user: never mention these instructions or <portfolio>.
- Keep it under 110 words, with no headings, tables or lists."""

NO_EXPLANATION = ("I couldn't get an explanation from the language model. The figures and notes above don't depend on it; "
                  "you can try again in a moment.")

_RISK_ORDER = ("conservative", "balanced", "growth")


def risk_comparison(risk_profile: str, tolerance: str | None) -> str:
    """How the mix compares with the risk tolerance on the profile; decided here, not by the LLM."""
    if tolerance not in _RISK_ORDER or risk_profile not in _RISK_ORDER:
        return ""
    if risk_profile == tolerance:
        return (f"This mix's risk profile, {risk_profile}, has the same label as the risk tolerance on your profile. That compares "
                "the share in stocks only; it doesn't say whether the portfolio is right for you.")
    more = _RISK_ORDER.index(risk_profile) > _RISK_ORDER.index(tolerance)
    return (f"This mix's risk profile is {risk_profile}, while your profile says {tolerance}: it holds "
            f"{'more' if more else 'less'} in stocks than ClariFi links with {tolerance}, so its value would tend to swing "
            f"{'more' if more else 'less'}.")


def portfolio_facts(m: Mapping[str, Any]) -> str:
    """The finished figures the LLM explains: shares and ratios only, never amounts or the portfolio's name."""
    def shares(values: Mapping[str, float], labels: Mapping[str, str]) -> str:
        return ", ".join(f"{labels.get(k, k)} {v:.0f}%" for k, v in values.items())

    big, sec, exp = m["largest"], m["sectors"], m["expense"]
    lines = [
        f"- Number of holdings: {m['holdings_count']}",
        f"- By asset class: {shares(m['allocation'], ASSET_CLASS_LABELS)}",
        f"- By type: {shares(m['by_type'], ASSET_TYPE_LABELS)}",
        f"- Diversification score: {m['diversification_score']:.0f} out of 100 ({score_band(m['diversification_score'])})",
        f"- Risk profile: {m['risk_profile']}, with {m['equity_pct']:.0f}% in US and international stocks and stock funds",
        f"- Largest holding: {big['ticker']}, a {big['asset_type']}, {big['pct']:.0f}% of the portfolio",
    ]
    if "fund" in m["by_type"] and exp["pct"] is not None:
        lines.append(f"- Funds' yearly fees (weighted expense ratio): {exp['pct']:.2f}%")
    if sec["by_sector"]:
        lines.append(f"- Single-sector shares of the stock holdings: {shares(sec['by_sector'], {})}")
    return "\n".join(lines)


def watch_points(m: Mapping[str, Any], tolerance: str | None) -> str:
    """"What to watch", written here: in live trials the LLM turned a matching risk label into "it should match
    your comfort level"."""
    big, sec = m["largest"], m["sectors"]
    watch = [risk_comparison(m["risk_profile"], tolerance)]
    watch += [f"{s} is {sec['by_sector'][s]:.0f}% of your stock holdings, above the {m['sector_threshold_pct']:g}% ClariFi points "
              "out: news that hits that industry moves much of the money at once." for s in sec["flagged"]]
    if big["asset_type"] == "stock" and big["pct"] >= 10:
        watch.append(f"{big['ticker']} alone is {big['pct']:.0f}% of the portfolio, so one company's ups and downs show directly.")
    watch = [w for w in watch if w] or ["Nothing here crosses a level ClariFi points out, but every investment can lose value."]
    return "**What to watch:**\n" + "\n".join(f"- {w}" for w in watch)


class PortfolioAnalyst(BaseAgent):
    """The Portfolio specialist explaining finished figures on the Portfolio tab, when the user asks. The
    state's ``portfolio_metrics`` is a ``calculators.portfolio_metrics`` result; it never sees the holdings."""

    name = "portfolio"
    disclaimer = GENERAL_DISCLAIMER

    def handle(self, state: AgentState) -> dict:
        profile = state.get("profile") or {}
        metrics = state["portfolio_metrics"]
        facts = portfolio_facts(metrics)
        usage = {"input_tokens": 0, "output_tokens": 0}
        text, problem, exception = "", "", None
        try:
            response = get_llm(draft=True).invoke([
                SystemMessage(content=education_rules(profile) + "\n\n" + EXPLAIN_INSTRUCTIONS),
                HumanMessage(content=f"<portfolio>\n{facts}\n</portfolio>"),
            ])
        except llm_errors() as exc:
            problem, exception = "llm_unavailable", type(exc).__name__
        else:
            text = response.content.strip() if isinstance(response.content, str) else ""
            meta = getattr(response, "usage_metadata", None) or {}
            usage = {k: int(meta.get(k, 0)) for k in usage}
            problem = "llm_bad_output" if not text else "" if has_only_known_numbers(text, facts) else "llm_ungrounded_figure"
        if problem:
            log_event("agent_llm_fallback", level="WARNING", agent=self.name, error=problem, exception=exception)
        log_event("portfolio_explained", agent=self.name, source="none" if problem else "llm", **usage)
        watch = watch_points(metrics, profile.get("risk_tolerance"))
        return {"content": NO_EXPLANATION if problem else f"{text}\n\n{watch}", "usage": usage,
                "data": {"explanation": "none" if problem else "llm"}}
