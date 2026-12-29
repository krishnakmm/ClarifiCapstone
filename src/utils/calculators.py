"""Deterministic financial math.

Monthly compounding: contributions arrive at the end of each month and the monthly rate is
``annual_rate / 12``. Rates are decimals, so ``0.05`` is 5%. A timeline in years is turned into
whole months (``round(years * 12)``), so half a year is six months.

``goal_simulation`` is the one that uses random numbers; its seed is fixed, so the same input gives the same answer.

These functions never round: callers round for display. The LLM never does this math.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np


def _months(years: float) -> int:
    if not isinstance(years, (int, float)) or isinstance(years, bool) or not math.isfinite(years):
        raise ValueError(f"years must be a number, got {years!r}")
    months = round(years * 12)
    if months <= 0:
        raise ValueError(f"years must be at least one month, got {years!r}")
    return months


def _check_amount(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a number of 0 or more, got {value!r}")


def _monthly_rate(annual_rate: float) -> float:
    if not isinstance(annual_rate, (int, float)) or isinstance(annual_rate, bool) or not math.isfinite(annual_rate):
        raise ValueError(f"annual_rate must be a number, got {annual_rate!r}")
    rate = annual_rate / 12.0
    if rate <= -1:
        raise ValueError(f"annual_rate is too low to compound, got {annual_rate!r}")
    return rate


def _annuity_factor(rate: float, months: int) -> float:
    """Future value of 1 paid at the end of each month for ``months`` months."""
    return float(months) if rate == 0 else ((1 + rate) ** months - 1) / rate


def future_value(principal: float, monthly: float, annual_rate: float, years: float) -> float:
    """Balance after ``years``: ``principal`` invested now plus ``monthly`` at each month's end."""
    _check_amount("principal", principal)
    _check_amount("monthly", monthly)
    rate, months = _monthly_rate(annual_rate), _months(years)
    return principal * (1 + rate) ** months + monthly * _annuity_factor(rate, months)


def required_monthly_contribution(target: float, principal: float, annual_rate: float, years: float) -> float:
    """Monthly amount that grows ``principal`` to ``target`` in ``years``. Never below 0: if the
    principal alone gets there, the answer is 0."""
    _check_amount("target", target)
    _check_amount("principal", principal)
    rate, months = _monthly_rate(annual_rate), _months(years)
    gap = target - principal * (1 + rate) ** months
    if gap <= 0:
        return 0.0
    return gap / _annuity_factor(rate, months)


def projection_series(principal: float, monthly: float, annual_rate: float, years: float) -> list[dict]:
    """Year-by-year rows: ``year``, ``contributed`` (principal plus monthly amounts so far),
    ``growth`` (balance minus contributed) and ``balance``. One row per full year, plus a last
    row for a part year; the last balance equals :func:`future_value`."""
    _check_amount("principal", principal)
    _check_amount("monthly", monthly)
    rate, months = _monthly_rate(annual_rate), _months(years)
    rows: list[dict] = []
    balance, contributed = float(principal), float(principal)
    for month in range(1, months + 1):
        balance = balance * (1 + rate) + monthly
        contributed += monthly
        if month % 12 == 0 or month == months:
            rows.append({
                "year": month / 12,
                "contributed": contributed,
                "growth": balance - contributed,
                "balance": balance,
            })
    return rows


def months_to_reach(target: float, principal: float, monthly: float, annual_rate: float, max_years: float) -> int | None:
    """Whole months until saving ``monthly`` from ``principal`` reaches ``target``; 0 if it already has, None if it
    doesn't within ``max_years``."""
    _check_amount("target", target)
    _check_amount("principal", principal)
    _check_amount("monthly", monthly)
    rate, balance = _monthly_rate(annual_rate), float(principal)
    for month in range(_months(max_years) + 1):
        if balance >= target - 0.005:
            return month
        balance = balance * (1 + rate) + monthly
    return None


def goal_simulation(target: float, principal: float, monthly: float, annual_rate: float, volatility: float, years: float,
                    paths: int = 1000, seed: int = 7) -> dict:
    """Monte Carlo: ``paths`` possible futures for a savings plan whose monthly returns vary at random.

    Returns ``chance`` (the share of paths, 0-1, that end at ``target`` or more) and ``bands``: for the start and each
    year's end, the balance that 10%, 50% and 90% of paths are below (``low``, ``middle``, ``high``). Monthly growth is
    lognormal, so a balance never goes below 0. Its average is ``annual_rate / 12``, as in ``future_value``, and
    ``volatility`` is the yearly standard deviation of returns, a decimal."""
    _check_amount("target", target)
    _check_amount("principal", principal)
    _check_amount("monthly", monthly)
    _check_amount("volatility", volatility)
    rate, months = _monthly_rate(annual_rate), _months(years)
    variance = math.log1p((volatility / math.sqrt(12) / (1 + rate)) ** 2)
    growth = np.random.default_rng(seed).lognormal(math.log1p(rate) - variance / 2, math.sqrt(variance), (months, paths))
    balance = np.full(paths, float(principal))
    bands = [{"year": 0.0, "low": float(principal), "middle": float(principal), "high": float(principal)}]
    for month in range(1, months + 1):
        balance = balance * growth[month - 1] + monthly
        if month % 12 == 0 or month == months:
            low, middle, high = (float(v) for v in np.percentile(balance, (10, 50, 90)))
            bands.append({"year": month / 12, "low": low, "middle": middle, "high": high})
    return {"chance": float(np.mean(balance >= target - 0.005)), "bands": bands}


def todays_money(amount: float, years: float, inflation: float) -> float:
    """What ``amount`` in ``years`` buys in today's money, with prices rising ``inflation`` a year (a decimal)."""
    if not 0 <= inflation < 1:
        raise ValueError(f"inflation must be between 0 and 1, got {inflation!r}")
    return amount / (1 + inflation) ** years


def cagr(begin: float, end: float, years: float) -> float:
    """Compound annual growth rate from ``begin`` to ``end`` over ``years``, as a decimal."""
    if not isinstance(begin, (int, float)) or isinstance(begin, bool) or not math.isfinite(begin) or begin <= 0:
        raise ValueError(f"begin must be a number above 0, got {begin!r}")
    _check_amount("end", end)
    if not isinstance(years, (int, float)) or isinstance(years, bool) or not math.isfinite(years) or years <= 0:
        raise ValueError(f"years must be a number above 0, got {years!r}")
    return (end / begin) ** (1 / years) - 1


# --------------------------------------------------------------------------- price trends

FLAT_PCT = 1.0   # a change smaller than this, either way, counts as "flat"


def moving_average(closes: list[float], window: int) -> list[float | None]:
    """The average of the last ``window`` closes at each point; None until there are that many."""
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window!r}")
    return [sum(closes[i + 1 - window: i + 1]) / window if i + 1 >= window else None for i in range(len(closes))]


def price_trend(days: list[str], closes: list[float], span_days: int) -> dict | None:
    """How a price moved over the last ``span_days`` calendar days, from daily closes (oldest first).

    It starts from the last close on or before that day, or from the first one there is. Percentages are
    0-100. ``largest_drop_pct`` is the biggest fall from any high to a later low. None with under two closes.
    """
    if len(days) != len(closes):
        raise ValueError("days and closes must have the same length")
    if len(days) < 2:
        return None
    wanted = (date.fromisoformat(days[-1]) - timedelta(days=span_days)).isoformat()
    first = min(max((i for i, d in enumerate(days) if d <= wanted), default=0), len(days) - 2)
    span, prices = days[first:], closes[first:]
    peak, drop = prices[0], 0.0
    for price in prices:
        peak = max(peak, price)
        drop = max(drop, (peak - price) / peak * 100)
    change_pct = (prices[-1] - prices[0]) / prices[0] * 100
    high, low = max(prices), min(prices)
    return {
        "start_day": span[0], "end_day": span[-1], "start": prices[0], "end": prices[-1],
        "change_pct": change_pct,
        "direction": "flat" if abs(change_pct) < FLAT_PCT else "up" if change_pct > 0 else "down",
        "high": high, "high_day": span[prices.index(high)], "low": low, "low_day": span[prices.index(low)],
        "largest_drop_pct": drop,
        "covers_span": first > 0 or (date.fromisoformat(span[0]) - date.fromisoformat(wanted)).days <= 10,
        "first_index": first,
    }


TREND_SPANS: tuple[tuple[str, int], ...] = (("1 month", 30), ("6 months", 183), ("1 year", 365))


def holding_trend(days: list[str], closes: list[float]) -> dict | None:
    """One holding's latest close, its day change, its change over each of ``TREND_SPANS`` (None where the
    history is too short), and its largest drop in six months. None with under two closes."""
    if len(closes) < 2:
        return None
    trends = {label: price_trend(days, closes, span) for label, span in TREND_SPANS}
    half = trends["6 months"]
    return {
        "price": closes[-1], "day": (closes[-1] - closes[-2]) / closes[-2] * 100, "as_of": days[-1],
        "changes": {label: t["change_pct"] if t["covers_span"] else None for label, t in trends.items()},
        "largest_drop": half["largest_drop_pct"] if half["covers_span"] else None,
    }


def rebased_comparison(histories: dict[str, tuple[list[str], list[float]]], span_days: int) -> dict | None:
    """Two or more price histories on the days they share, each rebased to 100 at the start of the last
    ``span_days`` calendar days, so their moves compare on one axis whatever their prices.

    ``histories`` maps a symbol to (days, closes), oldest first. Returns ``{"days", "series", "change_pct",
    "start_day", "end_day", "covers_span"}``, or None with fewer than two symbols or two shared days.
    """
    if len(histories) < 2:
        return None
    by_day = {sym: dict(zip(days, closes)) for sym, (days, closes) in histories.items()}
    shared = sorted(set.intersection(*(set(d) for d in by_day.values())))
    if len(shared) < 2:
        return None
    wanted = (date.fromisoformat(shared[-1]) - timedelta(days=span_days)).isoformat()
    first = min(max((i for i, d in enumerate(shared) if d <= wanted), default=0), len(shared) - 2)
    days = shared[first:]
    series = {sym: [prices[d] / prices[days[0]] * 100 for d in days] for sym, prices in by_day.items()}
    return {
        "days": days, "series": series,
        "change_pct": {sym: values[-1] - 100 for sym, values in series.items()},
        "start_day": days[0], "end_day": days[-1],
        "covers_span": first > 0 or (date.fromisoformat(days[0]) - date.fromisoformat(wanted)).days <= 10,
    }


# --------------------------------------------------------------------------- portfolio
#
# A holding is a mapping with ``quantity``, ``price``, ``asset_class``, ``asset_type`` and optionally
# ``sector`` and ``expense_ratio_pct`` (see src/agents/portfolio.py). Percentages are 0-100.

EQUITY_CLASSES = ("us_equity", "intl_equity")
SECTOR_EQUITY_CLASSES = ("us_equity", "intl_equity", "real_estate")   # what sector shares are measured against


SINGLE_STOCK_FLAG_PCT = 20.0      # a single stock above this share of the portfolio is pointed out
HIGH_EXPENSE_FLAG_PCT = 0.75      # a fund charging more than this a year is pointed out


def holding_value(holding) -> float:
    """Quantity × price."""
    return float(holding["quantity"]) * float(holding["price"])


def portfolio_value(holdings) -> float:
    """Total value of the holdings."""
    return sum(holding_value(h) for h in holdings)


def _total(holdings) -> float:
    total = portfolio_value(holdings)
    if not holdings or total <= 0:
        raise ValueError("a portfolio needs holdings with a total value above 0")
    return total


def allocation(holdings, by: str = "asset_class") -> dict[str, float]:
    """Share of the total value per ``by`` (a holding field), largest first, totalling 100.
    A missing or blank value counts under ``""``."""
    total = _total(holdings)
    shares: dict[str, float] = {}
    for h in holdings:
        key = h.get(by) or ""
        shares[key] = shares.get(key, 0.0) + holding_value(h) / total * 100
    return dict(sorted(shares.items(), key=lambda kv: -kv[1]))


def weighted_expense_ratio(holdings) -> dict:
    """Value-weighted expense ratio in percent. Stocks and cash count as 0; funds with no ratio are
    left out. ``coverage_pct`` is the share of the portfolio the figure covers; ``pct`` is ``None``
    when nothing is covered."""
    total = _total(holdings)
    covered = cost = 0.0
    for h in holdings:
        ratio = 0.0 if h["asset_type"] in ("stock", "cash") else h.get("expense_ratio_pct")
        if ratio is None:
            continue
        covered += holding_value(h)
        cost += holding_value(h) * float(ratio)
    return {"pct": cost / covered if covered else None, "coverage_pct": covered / total * 100}


def diversification_score(holdings) -> float:
    """Teaching heuristic, 0-100: ``50 × min(1, (1 − Σ class_weight²) / 0.75) + 50 × (1 − Σ stock_weight²)``.
    ``class_weight`` is each asset class's share; ``stock_weight`` each individual stock's share of the
    total, so funds aren't penalized."""
    total = _total(holdings)
    classes: dict[str, float] = {}
    stock_sq = 0.0
    for h in holdings:
        w = holding_value(h) / total
        classes[h["asset_class"]] = classes.get(h["asset_class"], 0.0) + w
        if h["asset_type"] == "stock":
            stock_sq += w * w
    class_part = min(1.0, (1 - sum(w * w for w in classes.values())) / 0.75)
    return 50 * class_part + 50 * (1 - stock_sq)


def equity_share(holdings) -> float:
    """Percent of the total in US and international equity."""
    shares = allocation(holdings, "asset_class")
    return sum(shares.get(c, 0.0) for c in EQUITY_CLASSES)


def risk_profile(holdings) -> str:
    """By equity share: below 40% conservative, 40-70% balanced, above 70% growth."""
    equity = equity_share(holdings)
    return "conservative" if equity < 40 else "growth" if equity > 70 else "balanced"


def sector_concentration(holdings, threshold_pct: float) -> dict:
    """Each sector's share of the equity holdings (asset classes in ``SECTOR_EQUITY_CLASSES``).
    Holdings with no sector count in the total but in no sector. Returns ``by_sector`` (largest
    first), ``known_pct`` (share of the equity with a sector) and ``flagged`` (sectors above
    ``threshold_pct``). No equity: empty, nothing flagged."""
    equity = [h for h in holdings if h["asset_class"] in SECTOR_EQUITY_CLASSES]
    total = portfolio_value(equity)
    if total <= 0:
        return {"by_sector": {}, "known_pct": 0.0, "flagged": []}
    by_sector: dict[str, float] = {}
    for h in equity:
        if h.get("sector"):
            by_sector[h["sector"]] = by_sector.get(h["sector"], 0.0) + holding_value(h) / total * 100
    by_sector = dict(sorted(by_sector.items(), key=lambda kv: -kv[1]))
    return {
        "by_sector": by_sector,
        "known_pct": sum(by_sector.values()),
        "flagged": [s for s, pct in by_sector.items() if pct > threshold_pct],
    }

def concentration_flags(holdings) -> dict:
    """Single stocks above ``SINGLE_STOCK_FLAG_PCT`` of the portfolio, and funds with an expense ratio above
    ``HIGH_EXPENSE_FLAG_PCT``: ``{"stocks": [{"ticker", "pct"}], "funds": [{"ticker", "expense_ratio_pct"}]}``,
    largest first."""
    total = _total(holdings)
    stocks = [{"ticker": h["ticker"], "pct": holding_value(h) / total * 100} for h in holdings
              if h["asset_type"] == "stock" and holding_value(h) / total * 100 > SINGLE_STOCK_FLAG_PCT]
    funds = [{"ticker": h["ticker"], "expense_ratio_pct": float(h["expense_ratio_pct"])} for h in holdings
             if h["asset_type"] == "fund" and h.get("expense_ratio_pct") is not None
             and float(h["expense_ratio_pct"]) > HIGH_EXPENSE_FLAG_PCT]
    return {"stocks": sorted(stocks, key=lambda s: -s["pct"]),
            "funds": sorted(funds, key=lambda f: -f["expense_ratio_pct"])}


# --------------------------------------------------------------------------- risk from past returns

def _sample_sd(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def volatility(returns: list[float], periods: int = 12) -> float | None:
    """Annualized volatility: the sample standard deviation of the period returns (decimals) × √periods.
    None for fewer than two returns or no variation."""
    if len(returns) < 2:
        return None
    sd = _sample_sd(returns)
    return sd * math.sqrt(periods) if sd > 0 else None


def sharpe_ratio(returns: list[float], risk_free: float = 0.03, periods: int = 12) -> float | None:
    """Annualized Sharpe ratio: the mean return above the risk-free rate (``risk_free`` a year, spread evenly over
    the periods) ÷ the sample standard deviation × √periods. None for fewer than two returns or no variation."""
    if len(returns) < 2:
        return None
    sd = _sample_sd(returns)
    if sd <= 0:
        return None
    excess = sum(r - risk_free / periods for r in returns) / len(returns)
    return excess / sd * math.sqrt(periods)


def month_end_closes(days: list[str], closes: list[float]) -> dict[str, tuple[str, float]]:
    """The last close of each calendar month, by "YYYY-MM": (day, close)."""
    out: dict[str, tuple[str, float]] = {}
    for day, close in zip(days, closes):
        out[day[:7]] = (day, close)
    return out


def portfolio_monthly_returns(histories: dict[str, tuple[list[str], list[float]]], weights: dict[str, float],
                              steady: dict[str, float] | None = None) -> dict | None:
    """Monthly returns of a portfolio held at fixed current ``weights`` (shares of the portfolio, any scale).

    ``histories`` maps a ticker to its daily (days, closes). ``steady`` holds weights that don't move (cash),
    counted at a 0% return. Holdings with neither are left out and the rest re-weighted; ``coverage_pct`` says how
    much of the portfolio the result covers. Months run from one month-end close to the next, on the months every
    holding used has prices for; the last month may be partial (it ends at ``end_day``). None with under two
    month-ends or nothing covered."""
    steady = steady or {}
    used = {t: month_end_closes(*histories[t]) for t in histories if weights.get(t, 0) > 0}
    covered = sum(weights[t] for t in used) + sum(steady.values())
    total = sum(weights.values()) + sum(steady.values())
    if not used or covered <= 0 or total <= 0:
        return None
    months = sorted(set.intersection(*(set(m) for m in used.values())))
    if len(months) < 2:
        return None
    returns = []
    for prev, cur in zip(months, months[1:]):
        moved = sum(weights[t] * (m[cur][1] / m[prev][1] - 1) for t, m in used.items())
        returns.append(moved / covered)
    first = next(iter(used.values()))
    return {"returns": returns, "months": months[1:], "start_day": first[months[0]][0], "end_day": first[months[-1]][0],
            "coverage_pct": covered / total * 100, "tickers": sorted(used)}


def portfolio_growth(histories: dict[str, tuple[list[str], list[float]]], weights: dict[str, float],
                     steady: dict[str, float] | None = None) -> tuple[list[str], list[float]] | None:
    """(days, values): how 100 invested on the first day all of ``histories`` share would have moved, with the
    portfolio kept at fixed ``weights``. Arguments as in ``portfolio_monthly_returns``, which misses falls inside a
    month. None with under two shared days or nothing covered."""
    prices = {t: dict(zip(*h)) for t, h in histories.items() if weights.get(t, 0) > 0}
    days = sorted(set.intersection(*(set(p) for p in prices.values()))) if prices else []
    if len(days) < 2:
        return None
    covered = sum(weights[t] for t in prices) + sum((steady or {}).values())
    values = [100.0]
    for prev, cur in zip(days, days[1:]):
        moved = sum(weights[t] * (p[cur] / p[prev] - 1) for t, p in prices.items())
        values.append(values[-1] * (1 + moved / covered))
    return days, values


def portfolio_metrics(holdings, sector_threshold_pct: float) -> dict:
    """Every figure the Portfolio tab and the Portfolio agent use, in one place. Raises ``ValueError``
    for a portfolio with no value."""
    holdings = list(holdings)
    total = _total(holdings)
    largest = max(holdings, key=holding_value)
    return {
        "total_value": total,
        "holdings_count": len(holdings),
        "allocation": allocation(holdings, "asset_class"),
        "by_type": allocation(holdings, "asset_type"),
        "diversification_score": diversification_score(holdings),
        "risk_profile": risk_profile(holdings),
        "equity_pct": equity_share(holdings),
        "expense": weighted_expense_ratio(holdings),
        "sectors": sector_concentration(holdings, sector_threshold_pct),
        "sector_threshold_pct": sector_threshold_pct,
        "largest": {"ticker": largest["ticker"], "asset_type": largest["asset_type"],
                    "pct": holding_value(largest) / total * 100},
        "flags": concentration_flags(holdings),
    }
