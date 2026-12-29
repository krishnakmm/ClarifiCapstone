# Configuration

How to check which settings are active, every setting ClariFi reads, and the switches that limit API calls while you develop.

- [Check what's active](#check-whats-active)
- [Where settings live](#where-settings-live)
- [Environment variables](#environment-variables)
- [config.yaml settings](#configyaml-settings)
- [Run modes](#run-modes)
- [Finer switches](#finer-switches)

## Check what's active

### Configuration report

A page showing every setting's value and where it came from, which keys are set (never their values), and warnings such as a missing key or a mistyped setting:

```
python -m src.core.config_report --open
```

The app also writes it to `docs/config-report.html` each time it starts. To see it in the running app, set `ADMIN_PASSPHRASE` in `.env`, restart the app and enter the passphrase under **Admin** in the sidebar. Then, in the Admin tab, choose **Services** and **Open the full config report**. The file describes your machine, so it's gitignored, and the committed docs pages don't link to it.

### Logs

Every turn and tool call writes one JSON line to stderr and to `logs/clarifi.jsonl`: the agents used, tools and their cache status, tokens, cost and time. Questions, holdings and keys are never logged. The Admin tab's **Metrics** reads this file.

## Where settings live

| Place | Holds | Committed? |
| :--- | :--- | :---: |
| `.env` | API keys and a few overrides. Edit it by hand | No (gitignored) |
| `.env.example` | The template for `.env`, with placeholders only | Yes |
| `config.yaml` | Every setting that isn't secret; the normal place to change behaviour | Yes |
| `src/core/config.py` | Defaults, and the checks each setting must pass | Yes |

**Which value wins:** a variable in your shell, then `.env`, then `config.yaml`, then the default in code. A blank value counts as unset.

Settings load once, so **restart the app** after a change. A bad value stops the app with a message that names the setting, for example `router.min_confidence must be <= 1, got 1.5`.

## Environment variables

### API keys

The app starts with no keys at all. Each key adds something, and each has a fallback.

| Variable | Used for | Without it |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` | The main LLM: the router, all six agents and the answer check | Keyword routing, and answers built from figures, passages and links |
| `GOOGLE_API_KEY` | Gemini, the fallback LLM when OpenAI is rate-limited, slow or down. It never answers a turn with your own portfolio loaded, because its free tier may use prompts to improve Google's products | No second LLM |
| `ALPHA_VANTAGE_API_KEY` | Live quotes: Market agent, Markets tab, MCP `get_quote` | yfinance, then saved prices |
| `TAVILY_API_KEY` | News search | Saved news, labelled as such |
| `LANGSMITH_API_KEY` | Tracing each answer's steps, tokens and latency, with amounts masked. A turn with your own portfolio loaded sends metadata only | Nothing is traced |
| `SERPAPI_API_KEY` | Not used: Tavily was chosen | Nothing changes |

You can also type the first four in the app's sidebar, under **Your API keys**. They last for that browser session only and are never saved or logged.

### Other variables

| Variable | Values | Overrides | Effect |
| :--- | :--- | :--- | :--- |
| `RUN_MODE` | `live` · `saved` · `offline` | `run_mode` | Whether the app makes real calls. See [Run modes](#run-modes) |
| `DATA_MODE` | `live` · `mock` | `data.mode` | Source of prices and news. `mock` forces saved data for both |
| `MODEL_NAME` | an OpenAI model | `llm.model` | The main chat model |
| `FALLBACK_MODEL_NAME` | a Gemini model | `llm.fallback_model` | The fallback model |
| `LANGSMITH_PROJECT` | a project name | `observability.langsmith_project` | Where traces go |
| `LOG_LEVEL` | `DEBUG` · `INFO` · `WARNING` · `ERROR` · `CRITICAL` | `log_level` | Log detail |
| `CACHE_DURATION_MINUTES` | whole number, 1 or more | both `cache.*_ttl_minutes` | How long prices and news stay cached |
| `ADMIN_PASSPHRASE` | any text; a secret | none | Unlocks the hidden **Admin** tab. Blank: the tab is off |

## config.yaml settings

### Language model

| Setting | Default | Allowed | What it does |
| :--- | :--- | :--- | :--- |
| `llm.model` | `gpt-4o-mini` | model name | OpenAI model (`MODEL_NAME` overrides) |
| `llm.temperature` | 0.2 | 0 – 2 | Answer randomness |
| `llm.timeout_seconds` | 30 | > 0 | Per-call timeout |
| `llm.max_retries` | 3 | ≥ 0 | OpenAI client retries, with backoff |
| `llm.fallback_model` | `gemini-3.5-flash-lite` | model name | Gemini model for the fallback (`FALLBACK_MODEL_NAME` overrides). Used only when `GOOGLE_API_KEY` is set |
| `llm.primary_max_retries_with_fallback` | 1 | ≥ 0 | OpenAI's retries when Gemini can take over, so nobody waits through the whole backoff first |
| `llm.live_agents` | `all` | `all` or a list of agents | Which agents may call the LLM. See [Finer switches](#finer-switches) |

### Routing and answer checks

| Setting | Default | Allowed | What it does |
| :--- | :--- | :--- | :--- |
| `router.mode` | `llm` | `llm` · `keyword` | `llm`: the LLM chooses the agent, with keyword rules as the fallback. `keyword`: the rules only ([below](#finer-switches)) |
| `router.max_agents` | 3 | ≥ 1 | Most agents used for one question |
| `router.min_confidence` | 0.5 | 0 – 1 | A class scoring at least this runs. When none does, the app asks once what the user meant, then takes its best guess |
| `router.max_query_chars` | 2000 | ≥ 1 | Longer questions are asked to be shortened |
| `router.max_messages_per_minute` | 20 | ≥ 1 | Most messages and button presses a minute in one conversation; more get a "please wait" reply |
| `evaluation.enabled` | `true` | `true` · `false` | An LLM checks that each Chat answer covers the question, and links the parts of a two-part answer (one more short call per answer). Buttons, mock agents and questions to the user skip it |
| `evaluation.timeout_seconds` | 10 | > 0 | If that check takes longer or fails, the answer is shown without it |
| `moderation.enabled` | `true` | `true` · `false` | Check each typed message with OpenAI's free moderation service before an agent is chosen. Needs the OpenAI key, and is off in `offline` mode. The built-in self-harm check always runs |
| `moderation.timeout_seconds` | 3 | > 0 | If the check takes longer or fails, the message carries on without it |

### Knowledge base

| Setting | Default | Allowed | What it does |
| :--- | :--- | :--- | :--- |
| `knowledge_base.categories` | 11 categories | non-empty list | Knowledge-base categories, in display order; the router picks from this list, and every article must use one |
| `embedding_model` | `sentence-transformers/all-MiniLM-L6-v2` | model name | Local embedding model for the knowledge base (no key) |
| `rag.chunk_size` | 800 | ≥ 1 | Characters per knowledge-base chunk |
| `rag.chunk_overlap` | 120 | 0 – chunk_size | Overlap between chunks |
| `rag.top_k` | 6 | ≥ 1 | Passages retrieved per question |
| `rag.min_score` | 0.30 | 0 – 1 | Passages scoring lower are dropped |
| `rag.index_dir` | `src/rag/vector_store` | folder path | The built knowledge-base index (gitignored); rebuild with `python -m src.rag.ingest` |
| `rag.embed_batch_size` | 32 | 1 – 1024 | Texts per embedding batch while building the index |
| `rag.query_rewrite` | `true` | `true` / `false` | Rewrite a follow-up ("How is it taxed?") into a standalone question before searching (needs the LLM) |
| `rag.history_turns` | 3 | 1 – 20 | Earlier exchanges the follow-up rewrite sees |
| `rag.candidate_pool` | 20 | top_k – 1000 | Passages gathered before variety and fusion pick `top_k` |
| `rag.mmr_lambda` | 0.7 | 0 – 1 | Maximal marginal relevance: 1 = relevance only, lower = more varied passages |
| `rag.max_per_article` | 2 | ≥ 0 | Most passages from one article; 0 = no cap |
| `rag.context_window` | 1 | 0 – 5 | Neighbouring passages of the same section sent to the LLM with each result, each side |
| `rag.hybrid` | `false` | `true` / `false` | Also rank by BM25 keywords and merge with meaning search by reciprocal rank fusion |
| `rag.rrf_k` | 60 | 1 – 1000 | The fusion's k; 60 is the usual choice |
| `rag.embedding_backend` | `auto` | `auto`, `onnx`, `sentence-transformers` | How the embedding model runs. `auto` uses the model's ONNX export with `onnxruntime` when it's installed (loads in about 1 s instead of about 13 s, the same vectors), otherwise sentence-transformers on PyTorch. An index built with one can be searched with the other |
| `rag.onnx_threads` | 0 | 0 – 256 | Threads per ONNX embedding call; 0 lets onnxruntime pick (one per core) |

### Market data, news and cache

| Setting | Default | Allowed | What it does |
| :--- | :--- | :--- | :--- |
| `cache.market_data_ttl_minutes` | 30 | ≥ 1 | How long a quote stays fresh in the cache |
| `cache.news_ttl_minutes` | 30 | ≥ 1 | How long a news search stays fresh |
| `cache.max_events` | 2000 | 1 – 100000 | Recent cache events kept per cache (in memory) for the Admin view's charts |
| `run_mode` | `live` | `live` · `saved` · `offline` | Whether the app makes real calls (`RUN_MODE` overrides). See [Run modes](#run-modes) |
| `data.mode` | `live` | `live` · `mock` | Default data source (`DATA_MODE` overrides) |
| `data.sources.market`, `data.sources.news` | not set | `live` · `mock` | Per-source override of `data.mode`; `DATA_MODE=mock` in the environment still forces mock. See [Run modes](#run-modes) |
| `market.timeout_seconds` | 10 | > 0 | Per-request timeout for Alpha Vantage and yfinance |
| `market.alpha_vantage_per_minute` | 5 | ≥ 0 | Alpha Vantage calls allowed per minute, by a local counter (free tier: 5) |
| `market.alpha_vantage_per_day` | 25 | ≥ 0 | Alpha Vantage calls allowed per UTC day (free tier: 25). Past either limit, quotes go straight to yfinance |
| `market.max_tickers` | 3 | ≥ 1 | Most tickers looked up for one chat answer |
| `news.timeout_seconds` | 10 | > 0 | Per-search timeout for Tavily |
| `news.max_results` | 5 | 1 – 20 | News results fetched per search |
| `news.days` | 3 | 1 – 365 | Only news published in the last N days |
| `news.ticker_days` | 7 | 1 – 365 | The same, for news about one ticker |

### Goals, portfolio and profile

| Setting | Default | Allowed | What it does |
| :--- | :--- | :--- | :--- |
| `goals.default_return_by_risk` | 0.03 / 0.05 / 0.07 | 0 – `goals.max_return` each | Assumed yearly return for conservative / balanced / growth |
| `goals.max_return` | 0.12 | > 0 – 1 | Highest yearly return Goal Planning accepts; a higher stated return is rejected with an explanation |
| `goals.max_years` | 50 | ≥ 1 | Longest goal timeline accepted, in years |
| `goals.short_timeline_years` | 3 | ≥ 0 | Goals shorter than this get a caution note |
| `goals.emergency_fund_months` | 3 | 1 – 24 | Months of essential costs in an estimated emergency fund |
| `goals.retirement_multiple` | 25 | 10 – 50 | Estimated retirement target, as a multiple of yearly spending |
| `goals.home_down_payment` | 0.20 | > 0 – 1 | Down payment in an estimated home goal, as a share of the price |
| `goals.home_closing_costs` | 0.03 | 0 – 0.2 | Closing costs in an estimated home goal, as a share of the price |
| `goals.emergency_monthly_up_to` | 8000 | ≥ 0 | In reply to the emergency-fund question, a plain amount up to this is monthly costs; above it, the whole fund |
| `goals.retirement_monthly_up_to` | 20000 | ≥ 0 | In reply to the retirement question, a plain amount up to this is monthly spending; above it, the whole target |
| `goals.home_price_from` | 100000 | ≥ 0 | In reply to the home question, a plain amount from this is the home's price; below it, the amount to save |
| `portfolio.sector_concentration_pct` | 35 | > 0 – 100 | A sector above this share of a portfolio's equity holdings is flagged |
| `portfolio.max_upload_kb` | 1024 | 1 – 10240 | Largest portfolio file accepted, in KB |
| `portfolio.max_rows` | 200 | 1 – 5000 | Most holdings accepted in one portfolio file |
| `portfolio.update_max_tickers` | 10 | 1 – 25 | Most holdings in one market update, largest first. Each costs one Tavily search |
| `profile.max_name_chars` | 40 | 1 – 100 | Longest name accepted on the Profile tab; also the longest goal name |
| `profile.max_goals` | 5 | 1 – 20 | Most goals in a profile's goal list |

### Logs, tracing, reports and tests

| Setting | Default | Allowed | What it does |
| :--- | :--- | :--- | :--- |
| `log_file.enabled` | `true` | `true` · `false` | Also write every log line (JSON, already redacted) to a file that keeps them across restarts; the Admin view's Metrics reads it |
| `log_file.path` | `logs/clarifi.jsonl` | non-empty path | Where the log file is written; relative paths are from the repo root. `logs/` is gitignored |
| `log_file.max_kb` | 5120 | 16 – 102400 | At this size the file is renamed `clarifi.jsonl.1` and a new one starts |
| `log_file.backups` | 3 | 1 – 20 | Older files kept (`.1` newest); the oldest is deleted |
| `config_report.on_startup` | `true` | `true` · `false` | Write the configuration report ([above](#configuration-report)) once each time the app starts |
| `config_report.path` | `docs/config-report.html` | non-empty path | Where the report is written; relative paths are from the repo root |
| `admin.refresh_seconds` | 5 | 1 – 300 | How often the Admin view's cache dashboard refreshes itself |
| `admin.chart_minutes` | 30 | 1 – 1440 | How far back the cache dashboard's charts reach |
| `admin.latency_target_ms` | 6000 | 1 – 600000 | Latency target drawn on the Admin view's Metrics charts (single-agent answers under 6 s at the 95th percentile) |
| `observability.langsmith_project` | `clarifi` | non-empty name | LangSmith project traces go to. Tracing is on only when `LANGSMITH_API_KEY` is set |
| `observability.sample_rate` | 1.0 | 0 – 1 | Share of graph runs traced. Lower it to stay within the free tier's monthly trace allowance |
| `observability.run_modes` | `[live]` | list of `live`, `saved`, `offline` | Run modes that are traced. `saved` and `offline` aren't by default, since their answers cost nothing |
| `observability.prices_per_million_tokens` | `gpt-4o-mini`: 0.15 in, 0.60 out | model: `{input, output}`, USD ≥ 0 | Prices for the cost per turn in the log (`cost_usd`) and the Admin view's Metrics. A turn is priced at `llm.model`'s price, so a turn the Gemini fallback answered is an estimate; a model not listed shows no cost. Check the list price before relying on it |
| `perf.iterations` | 20 | 1 – 1000 | Performance tests (`pytest -m perf`): timed calls per measurement |
| `perf.workers` | 4 | 1 – 32 | Performance tests: parallel workers for the concurrent-turns test |
| `perf.search_p95_ms` | 50 | > 0 | Performance tests: a knowledge-base search's 95th-percentile budget, in ms (measured about 2 ms offline, about 12 ms with the real model) |
| `perf.turn_p95_ms` | 250 | > 0 | Performance tests: a whole Chat turn's 95th-percentile budget without the LLM (keyword routing, mock data), in ms (measured about 20 ms) |

## Run modes

One switch for the whole app. Set it for a terminal session, then start the app:

```powershell
$env:RUN_MODE = "saved"; python -m streamlit run src/web_app/app.py      # Windows PowerShell
```
```bash
RUN_MODE=saved python -m streamlit run src/web_app/app.py                 # macOS / Linux
```

| `run_mode` | Prices and news | LLM | Use it for |
| :--- | :--- | :--- | :--- |
| `live` (default) | Real, through the cache | Real calls | Normal use and demos |
| `saved` | Saved copies | A saved answer if this exact prompt has one; otherwise one real call, which is then saved | Everyday work on prompts and flows |
| `offline` | Saved copies | Saved answers only; without one, the agent answers without the LLM | Layout work, or no internet |

The sidebar says so whenever the mode isn't `live`. In `saved` mode, typed messages still go through OpenAI's free moderation check.

**Refreshing the saved copies**

| What | Command | Cost |
| :--- | :--- | :--- |
| Quotes and price history | `python -m src.data.build_quote_snapshot`, then again with `--history` | None |
| Headlines | `python -m src.data.build_news_snapshot` | 26 Tavily searches |
| LLM answers for the sample profile | `python -m src.data.build_saved_answers` | One short LLM call per changed prompt |

## Finer switches

To work on one agent without paying for the others, set these in `config.yaml`:

| Setting | Values | Controls |
| :--- | :--- | :--- |
| `data.sources.market`, `data.sources.news` | `live` · `mock` | Where prices and news come from, each on its own |
| `router.mode` | `llm` · `keyword` | `keyword` picks agents with rules and saves one LLM call per question |
| `llm.live_agents` | `all`, or a list from `finance_qa`, `portfolio`, `market`, `goals`, `news`, `tax_qa` | Which agents may call the LLM. The rest answer without it and say so. An empty list turns the LLM off everywhere |

For example, to work on the Market agent alone:

```yaml
data:
  mode: mock
  sources:
    market: live
router:
  mode: keyword
llm:
  live_agents: [market]
```

`DATA_MODE=mock` in the environment beats all of these, so it always guarantees no price or news calls.
