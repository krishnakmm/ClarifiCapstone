"""Capture real headlines once for offline use: ``mock_market_data/news_snapshot.json``.

Runs one general search and one for each ticker in ``TICKERS``, exactly as the News agent words them, and
keeps the title, link, source, date and a short snippet. The app reads the file in mock mode and when
Tavily fails, and always says the headlines are saved.

Run from the repo root. **Each search costs one Tavily credit**, so run it on request only:

    python -m src.data.build_news_snapshot --count   # how many searches it would make; no calls
    python -m src.data.build_news_snapshot
    python -m src.data.build_news_snapshot --thin    # redo only searches with under 2 usable headlines, looking back 30 days

The file is only written if at least ``MIN_SHARE`` of the searches worked, so a failure never replaces a
good snapshot.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from src.agents.news import SEARCH_RESULTS, ticker_query, without_tips
from src.core.config import get_settings
from src.data import news_api

MIN_SHARE = 0.8
MIN_USABLE = 2                        # a search with fewer is "thin"
THIN_DAYS = 30
SNIPPET_CHARS = 300
GENERAL_QUERY = "What's happening in the financial markets today?"
# The tickers most often asked about or held in the sample portfolios.
TICKERS = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK.B", "JPM", "JNJ", "KO", "COST", "XOM",
           "VTI", "VOO", "QQQ", "VT", "VXUS", "SCHD", "BND", "VBTLX", "TLT", "VTIP", "O", "IAU")


def wanted_searches() -> dict[str, tuple[str, int]]:
    """Each search's name in the file -> (the query, how many days back)."""
    settings = get_settings()
    return {"general": (GENERAL_QUERY, settings.news_days)} | {
        news_api.search_key(ticker_query(t)): (ticker_query(t), settings.news_ticker_days) for t in TICKERS}


def usable(items: list[news_api.NewsItem]) -> int:
    """Headlines left once the agent has dropped stock tips and quote pages."""
    return len(without_tips({"items": items})["items"])   # type: ignore[typeddict-item]


def build(search: Callable[[str, int], list[news_api.NewsItem]], wanted: dict[str, tuple[str, int]],
          kept: dict[str, list] | None = None) -> tuple[dict, list[str]]:
    """(the snapshot, the searches that failed). ``search(query, days)`` returns items or raises. A new result
    replaces one in ``kept`` only if it has more usable headlines."""
    searches, failed = dict(kept or {}), []
    for key, (query, days) in wanted.items():
        try:
            items = search(query, days)
        except news_api._SourceFailed as exc:
            failed.append(f"{key} ({exc.reason})")
            continue
        if key in searches and usable(items) <= usable(searches[key]):
            continue
        searches[key] = [{**item, "snippet": item["snippet"][:SNIPPET_CHARS]} for item in items]
    return {
        "_note": "Real headlines captured once from Tavily by src/data/build_news_snapshot.py, for offline use. Not live.",
        "kind": "snapshot",
        "source": "tavily",
        "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "searches": searches,
    }, failed


def main(argv: list[str] | None = None, client: news_api.NewsClient | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture real headlines once for offline use.")
    parser.add_argument("--count", action="store_true", help="say how many searches it would make, and stop")
    parser.add_argument("--thin", action="store_true", help="redo only the searches with too few usable headlines")
    parser.add_argument("--out", type=Path, default=news_api.NEWS_SNAPSHOT_PATH)
    args = parser.parse_args(argv)
    wanted, kept = wanted_searches(), None
    total = len(wanted)
    if args.thin:
        kept = json.loads(args.out.read_text(encoding="utf-8"))["searches"]
        wanted = {k: (query, THIN_DAYS) for k, (query, _) in wanted.items() if usable(kept.get(k, [])) < MIN_USABLE}
    if args.count:
        print(f"{len(wanted)} Tavily searches.")
        return 0
    client = client or news_api.NewsClient()
    snapshot, failed = build(lambda query, days: client._tavily(query, SEARCH_RESULTS, days), wanted, kept)
    if failed:
        print("Failed: " + ", ".join(failed), file=sys.stderr)
    if len(snapshot["searches"]) < MIN_SHARE * total:
        print(f"Only {len(snapshot['searches'])} of {total} searches worked, so nothing was written.", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {sum(map(len, snapshot['searches'].values()))} headlines from {len(snapshot['searches'])} searches to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
