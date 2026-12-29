# API reference

ClariFi's public interfaces, for code that drives ClariFi without the UI and for the MCP server. Each function's docstring says the same as its entry here. Every example runs offline as written, from the repo root (`tests/test_readme_examples.py` runs them). The comments show sample output; real figures depend on your keys and mode.

## Conversation: `src/workflow/workflow.py`

```
build_graph(checkpointer=None) -> CompiledStateGraph
run_turn(graph, query: str, thread_id: str, portfolio: dict | None = None, profile: UserProfile | None = None, on_progress=None, on_draft=None) -> TurnResult
resume_turn(graph, allowed: bool, thread_id: str, profile: UserProfile | None = None, on_progress=None, on_draft=None) -> TurnResult
run_button(graph, button: str, thread_id: str, *, query: str, details=None, tickers=None, agents=None, profile=None, portfolio=None, on_progress=None) -> TurnResult
```

* **`build_graph`** compiles the LangGraph graph: prepare → route → permission → the agents (or out of scope) → synthesizer. It keeps each thread's memory in a checkpointer (in memory by default). Build it once and reuse it.
* **`run_turn`** answers one typed message in a thread. `thread_id` keeps a conversation's memory; `portfolio` is a portfolio the user loaded; `profile` is a `UserProfile`. It **never raises**: an empty, overlong or unsafe message, too many messages in a minute, or an internal error each come back as a normal `TurnResult` with a friendly answer.
* **`resume_turn`** carries on a turn that stopped to ask permission. When a turn would send the user's own holdings to the LLM, it comes back with `approval` set and no answer yet; pass the user's yes or no as `allowed`.
* **`on_progress`**, on all three, is called with each graph node's name as it starts (`prepare`, `route`, `permission`, each specialist, `synthesizer`), once per node; Chat uses it for its progress line. It may be called from another thread, and an error in it never stops the turn.
* **`on_draft`**, on `run_turn` and `resume_turn`, is called with `(agent, run_id, piece)` as a specialist's answer is written: OpenAI streams the answer-writing calls (`get_llm(draft=True)`) while it's set. The pieces are raw: Chat shows them through `synthesizer.preview`, which lets through only complete sentences that pass the output guard, with the user's name put back, and replaces the draft with the final answer when the turn ends. A new `run_id` is a new answer. Same threading and error rules as `on_progress`.
* **`run_button`** runs the agents behind a button (`BUTTONS`: `explain_portfolio`, `market_update`, `recent_news`, `explain_plan`) through the same graph, skipping only the classifier. It never raises, and `results` always has every agent asked for. An unknown `button` is a programming error (`KeyError`).

**`TurnResult`** (`src/core/state.py`): `answer` (markdown, merged across agents), `disclaimer` (never empty), `agents` (the `AgentName`s that answered: `finance_qa`, `portfolio`, `market`, `goals`, `news`, `tax_qa`), `citations`, `results` (one `AgentResult` per agent), `trace` (the turn's log record: route, router, tools, latency, tokens, errors). Optional: `question` (the message as kept, private figures removed), `choices` (replies to offer when the app asks what the user meant), `approval` (waiting for permission), `disclaimer_notes` (notes about this answer).

**`AgentResult`**: `agent`, `content` (markdown, without the disclaimer), `citations` (each a `Citation`: `title`, `source`, `category`, `url`, `kind` `"kb"` or `"news"`, and `article_id` for a knowledge-base article), `data` (figures for cards and charts), `freshness` (`status` `live`, `cached` or `fallback`; `as_of`; `provider`), `tools_called`, `usage` (tokens), `latency_ms`, `disclaimer`, `needs_input` (the content is a question back), `error` (a short code such as `llm_unavailable`, or `None`).

```python
from src.core.state import default_profile
from src.workflow.workflow import build_graph, run_turn

graph = build_graph()
profile = {**default_profile(), "risk_tolerance": "balanced", "name": "Sam"}
turn = run_turn(graph, "How much do I need to save each month for $10,000 in 3 years?", "demo-thread", profile=profile)
print(turn["agents"])            # ['goals']
print(turn["answer"])            # "Here's how the numbers work out, Sam. To reach **$10,000** in **3 years**, you'd need to save about **$258.04 a month**. ..."
print(turn["disclaimer"])
print(turn.get("disclaimer_notes"))
```

## Calculators: `src/utils/calculators.py`

Plain functions, no I/O. Rates are decimals (`0.05` = 5% a year), money is in dollars, contributions are monthly at each month's end. Each raises `ValueError` for a negative or non-numeric amount, or a time under one month.

| Function | Returns |
| :--- | :--- |
| `future_value(principal, monthly, annual_rate, years)` | The balance after `years` |
| `required_monthly_contribution(target, principal, annual_rate, years)` | The monthly saving that reaches `target`; 0 if `principal` alone gets there |
| `projection_series(principal, monthly, annual_rate, years)` | Year-by-year rows: `year`, `contributed`, `growth`, `balance` |
| `months_to_reach(target, principal, monthly, annual_rate, max_years)` | Whole months to reach `target`, or `None` if not within `max_years` |
| `todays_money(amount, years, inflation)` | What `amount` in `years` buys today |
| `goal_simulation(target, principal, monthly, annual_rate, volatility, years)` | Monte Carlo: the share of 1,000 simulated futures that reach `target`, and the 10%, 50% and 90% balances for each year. A fixed seed repeats the same answer |
| `cagr(begin, end, years)` | Compound annual growth rate |
| `allocation(holdings, by="asset_class")` | Each group's share of the total, in percent, largest first |
| `weighted_expense_ratio(holdings)` | `{"pct", "coverage_pct"}`: the value-weighted fee, and the share of the portfolio it covers |
| `diversification_score(holdings)` | A 0–100 teaching score across asset classes and single stocks |
| `risk_profile(holdings)` | `conservative` (under 40% equity), `balanced` or `growth` (over 70%) |
| `sector_concentration(holdings, threshold_pct)` | `{"by_sector", "known_pct", "flagged"}` over the equity holdings |
| `concentration_flags(holdings)` | Single stocks over 20% and funds charging over 0.75% a year |
| `volatility(returns, periods=12)` / `sharpe_ratio(returns, risk_free=0.03, periods=12)` | Annualized figures from period returns, or `None` with fewer than two |
| `portfolio_growth(histories, weights, steady=None)` | `(days, values)`: how 100 invested would have moved with the portfolio kept at fixed weights, or `None` with too little shared history |
| `portfolio_metrics(holdings, sector_threshold_pct)` | Every figure above for one portfolio, as the Portfolio tab and agent use them |

A holding is a dict with `ticker`, `quantity`, `price`, `asset_class` (`us_equity`, `intl_equity`, `bond`, `real_estate`, `cash` or `other`), `asset_type` (`stock`, `fund` or `cash`), and optionally `sector` and `expense_ratio_pct`.

```python
from src.utils.calculators import allocation, future_value, months_to_reach, required_monthly_contribution, todays_money

print(round(required_monthly_contribution(10_000, 0, 0.05, 3), 2))   # 258.04
print(round(future_value(1_000, 200, 0.05, 10), 2))                  # 32703.47
print(months_to_reach(10_000, 0, 250, 0.05, 10))                     # 38
print(round(todays_money(10_000, 10, 0.03), 2))                      # 7440.94
holdings = [{"ticker": "VTI", "quantity": 10, "price": 250, "asset_class": "us_equity", "asset_type": "fund"},
            {"ticker": "BND", "quantity": 20, "price": 75, "asset_class": "bond", "asset_type": "fund"}]
print(allocation(holdings))                                          # {'us_equity': 62.5, 'bond': 37.5}
```

## Market data and news: `src/data/market_api.py`, `src/data/news_api.py`

```
get_quote(symbol: str, *, holding: bool = False) -> Quote
get_history(symbol: str, *, holding: bool = False) -> History
get_fundamentals(symbol: str) -> Fundamentals
search_news(query: str, max_results: int | None = None, days: int | None = None) -> NewsResult
```

Every call goes through the 30-minute cache and moves on to the next source when one fails, with no retry. The answer always says where it came from in `freshness`: `status` is `cached` (from the cache), `live` (just fetched) or `fallback` (an expired cache entry or a saved file); `provider` is `alpha_vantage`, `yfinance`, `tavily`, `snapshot` (real figures saved earlier) or `sample_data`; `as_of` is when the data is from. `cache_status` is `hit`, `miss` or `fallback`.

| Function | Order it tries | Returns | Raises |
| :--- | :--- | :--- | :--- |
| `get_quote` | cache → Alpha Vantage → yfinance → expired cache → `quotes.json` | `symbol`, `price`, `change`, `change_pct`, `volume`, `trading_day`, `fetched_at` | `InvalidSymbol`, `SymbolNotFound`, `QuoteUnavailable` |
| `get_history` | cache → yfinance → Alpha Vantage → expired cache → `history.json` | up to a year of daily `days` and `closes`, oldest first | `InvalidSymbol`, `HistoryUnavailable` |
| `get_fundamentals` | cache → yfinance → Alpha Vantage → expired cache → `fundamentals.json` if you've built it (`python -m src.data.build_quote_snapshot --fundamentals`; not in the repo), with the 52-week range from `history.json` otherwise | `name`, `sector` or a fund's `category`, `pe_ratio`, `dividend_yield_pct`, `week52_low`/`high` (each `None` when unknown) | `InvalidSymbol`, `FundamentalsUnavailable` |
| `search_news` | cache → Tavily → expired cache → `news_snapshot.json` → `news.json` | `query`, `items` (each `title`, `url`, `source`, `published`, `snippet`), `fetched_at` | `ValueError` (empty query), `NewsUnavailable` |

`holding=True` is for looking up the user's own holdings: the symbol stays out of the logs. With `DATA_MODE=mock`, only the saved files are read.

```python
from src.data.market_api import get_quote
from src.data.news_api import search_news

quote = get_quote("VTI")
print(quote["price"], quote["trading_day"], quote["freshness"])   # e.g. 294.3 2026-12-11 {'status': 'fallback', ...}
news = search_news("stock market")
print([item["title"] for item in news["items"]][:3], news["freshness"]["provider"])
```

## Knowledge-base search: `src/rag/retriever.py`

```
search(query: str, k: int | None = None, category: str | None = None, topic: str | None = None) -> list[dict]
to_citation(result: dict) -> Citation
```

* **`search`** returns the `k` best passages (default `rag.top_k` in `config.yaml`) that score at least `rag.min_score`, best first, from the articles and the glossary. A question that joins topics with "and", "or" or "vs" is also searched part by part, and the results take turns. `category` limits it to one of `knowledge_base.categories`; `topic` to `"Finance Q&A"` or `"Tax Education"`. Each result has the passage `text`, its `score` (cosine similarity) and `rank`, and the metadata a citation traces back to: `article_id`, `title`, `topic`, `category`, `section`, `source`, `references`, `tax_year`, `kind` (`article` or `glossary`). An empty list means nothing relevant was found. Raises `ValueError` (empty query, `k` under 1, unknown category or topic), `IndexNotBuilt` (run the ingest command) or `EmbeddingModelUnavailable`.
* **`to_citation`** turns a result into the shared `Citation`. Its `article_id` is the article that a source under a chat answer opens in the Knowledge tab.
* **`python -m src.rag.ingest`** builds the index (see the [README](../README.md#quick-start)); `--check` only checks and chunks. It exits with 1 and the reason if an article fails its checks.

```python
from src.rag.retriever import search, to_citation

for result in search("What is an expense ratio?", k=2):
    print(result["rank"], round(result["score"], 2), result["title"], "|", to_citation(result)["category"])
```

## MCP tools: `src/mcp_server/server.py`

Started by an AI assistant over stdio (`python -m src.mcp_server.server`; setup in [MCP server](mcp-server.md)). Each tool is also a plain function you can call. Every response carries a `disclaimer`; a call that can't be answered raises `ToolProblem`, whose message is shown to the assistant.

| Tool | Arguments | Returns |
| :--- | :--- | :--- |
| `search_knowledge_base` | `query`, `k=4` (1–20), `category=None`, `topic=None` | `count`, `results` (each `text`, `section`, `score`, `article_id`, `tax_year`, `citation`), `note` when nothing matches |
| `get_article` | `article_id` | The whole article: `title`, `topic`, `category`, `summary`, `body`, `tax_year`, `last_reviewed`, `references` |
| `get_glossary_term` | `term` | `term`, `definition`, `category`, `related`, `articles` |
| `list_categories` | none | `categories`: each `name`, `topic`, `articles`, `glossary_terms` |
| `get_quote` | `symbol` | The quote above, plus `source` (a readable label) |
| `analyze_portfolio` | `holdings` (as in the calculators, plus optional `name`), `name="Your portfolio"` | `summary` (plain language) and `analysis` (the figures) |

```python
from src.mcp_server.server import analyze_portfolio, get_glossary_term

print(get_glossary_term("expense ratio")["definition"])
result = analyze_portfolio([{"ticker": "VTI", "quantity": 10, "price": 250, "asset_class": "us_equity", "asset_type": "fund"},
                            {"ticker": "BND", "quantity": 20, "price": 75, "asset_class": "bond", "asset_type": "fund"}])
print(result["summary"])
```
