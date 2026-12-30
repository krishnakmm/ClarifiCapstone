# ClariFi: Your AI Financial Literacy Coach

[![Tests](https://github.com/krishnakmm/ClarifiCapstone/actions/workflows/tests.yml/badge.svg)](https://github.com/krishnakmm/ClarifiCapstone/actions/workflows/tests.yml)

**▶ Demo video:** [youtu.be/UTXw7w-YBuQ](https://www.youtube.com/watch?v=UTXw7w-YBuQ)

ClariFi helps beginner investors understand money. Ask a question in plain English, and an orchestrator sends it to the right specialists out of six AI agents. Their answers are grounded in a curated knowledge base, live market data and news, and tested financial calculators.

ClariFi teaches; it never tells anyone what to buy, sell or hold. Every answer carries an educational disclaimer.

**Contents:** [Problem](#the-problem) · [Features](#what-it-does) · [Quick start](#quick-start) · [Usage](#usage-examples) · [Architecture](#architecture) · [Technology](#technology-choices) · [Results](#results) · [API](#api-reference) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations-and-roadmap) · [More docs](#documentation)

## The problem

Many beginners want to invest but are held back by jargon, too many choices and fear of costly mistakes. Human advisors often ask for high minimums, and robo-advisors sell products without teaching the ideas behind them. ClariFi explains those ideas at the user's own level, using the user's own goals and portfolio.

## What it does

| Agent | What it helps with |
| :--- | :--- |
| **Finance Q&A** | Explains investing and money basics from 108 curated articles, with numbered citations |
| **Portfolio Analysis** | Explains a portfolio's mix, diversification, fees, risk and concentration |
| **Market Analysis** | Looks up stock and fund prices, trends and fundamentals, and says how fresh they are |
| **Goal Planning** | Turns "I want to save $10,000 in 3 years" into a monthly plan, with the chance of reaching it over 1,000 simulated futures |
| **News Synthesizer** | Sums up recent financial news, with links to each source |
| **Tax Education** | Explains 401(k)s, IRAs, HSAs and capital gains, naming the tax year for figures |

The web app has six tabs: Profile, Chat, Knowledge, Goals, Portfolio and Markets. An [MCP server](docs/mcp-server.md) offers the same tools to other AI assistants, such as Claude Desktop.

## Quick start

You need **Python 3.12**. Run these from the repository root.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env                  # then add your keys by hand (optional)
python -m src.rag.ingest                     # build the knowledge-base index, once
python -m streamlit run src/web_app/app.py   # opens http://localhost:8501
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                         # then add your keys by hand (optional)
python -m src.rag.ingest
python -m streamlit run src/web_app/app.py
```

**Docker**

```
docker compose up --build -d                 # http://localhost:8501
docker compose down                          # stop it
```

The index build downloads a small search model (about 90 MB) the first time. The Docker image already includes the model and the index.

**MCP server (optional):** to use ClariFi's tools from Claude Desktop, add the server to its config file. Claude Desktop then starts it for you with `python -m src.mcp_server.server`. See [MCP server setup](docs/mcp-server.md#set-it-up-in-claude-desktop).

### API keys

**The app runs without any keys.** It then routes by keywords and a knowledge-base search, and answers with figures, passages and links instead of full explanations. Add keys to `.env`, or type them in the app's sidebar for one session:

| Key | Adds | Without it |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` | The LLM for routing and explanations. **The one that matters most** | Answers without an LLM |
| `GOOGLE_API_KEY` | Gemini, when OpenAI is unavailable | No second LLM |
| `ALPHA_VANTAGE_API_KEY` | Live quotes | yfinance, then saved prices |
| `TAVILY_API_KEY` | Live news | Saved news |

To make no outside calls at all, set `RUN_MODE=offline` before starting the app. Every setting is explained in [Configuration](docs/configuration.md).

## Usage examples

Start on the **Profile** tab: save a profile, or choose **Try a sample profile**. Then ask in **Chat**:

| Ask | Who answers |
| :--- | :--- |
| "What is an ETF?" | Finance Q&A |
| "How diversified is my portfolio?" (load a sample on the Portfolio tab first) | Portfolio Analysis |
| "How has SPY done this year?" | Market Analysis |
| "How much do I need to save each month for $10,000 in 3 years?" | Goal Planning |
| "Any market news today?" | News Synthesizer |
| "Roth IRA or traditional IRA: what's the difference?" | Tax Education |
| "How is Apple doing, and how much of it do I own?" | Market and Portfolio, side by side |
| "Is my portfolio on track for my goal?" | Portfolio, then Goal Planning |

**What an answer looks like.** Badges show which agents answered, how the question was routed, and where the data came from and when:

![A chat answer to "How is Apple doing, any news on it, and how much of it do I own?", with badges for three agents, LLM routing at 94%, and live data](docs/images/chat-answer-badges.png)

Click a knowledge-base source under an answer to open its article in the Knowledge tab. "How this was answered", below each answer, shows the route reason, tools, time, tokens and cost:

![The "How this was answered" panel for the same answer: 11708 ms, 5545 tokens in, 732 out, a cost of $0.0013, and four tools called](docs/images/how-this-was-answered.png)

Follow-ups work too: after a question about Apple's price, "What about Microsoft?" is understood. After a general or tax answer, so is "Explain your second point more simply". The other tabs work without Chat, for browsing articles, trying out savings plans, analyzing a portfolio and looking up prices. The app includes [21 sample portfolios](src/data/sample_portfolios/README.md).

## Architecture

```mermaid
flowchart TD
    U([User]) --> UI[Streamlit web app]
    UI --> IG[Input guard<br/>removes private numbers, safety check]
    IG --> O[Orchestrator Agent, LangGraph<br/>LLM classifier, plan, policy checks]
    O -->|one to three agents| A[Finance Q&A · Portfolio Analysis · Market Analysis<br/>Goal Planning · News Synthesizer · Tax Education]
    A --> S[Answer Synthesizer<br/>merge, evaluate, output guard, disclaimer]
    S --> UI
    A --> TOOLS
    X([Claude Desktop]) --> M[MCP server] --> TOOLS
    subgraph TOOLS[" "]
        direction LR
        T[(Shared tools<br/>knowledge base · market data · news · calculators)] -.-> C
    end
    C@{ shape: cloud, label: "Outside data<br/>Alpha Vantage<br/>yfinance<br/>Tavily" }
    style TOOLS fill:none,stroke:#999
    style C stroke-dasharray: 4 4
```

1. **Input guard.** Removes private numbers, hides the user's name and checks for unsafe messages.
2. **Orchestrator.** An LLM scores the question against each agent's subject. Plain code picks one to three agents, asks a short question when the meaning is unclear, and asks permission before the user's own holdings reach the LLM.
3. **Specialists.** They run alone, side by side, or in order when one needs another's result. Python functions do every calculation; the LLM explains the results.
4. **Answer Synthesizer.** Merges the answers, checks that the question is covered, removes advice wording, even soft suggestions such as "you might want to sell", and adds the disclaimer.

The conversation is remembered between questions. If an outside service fails, ClariFi moves to the next source and says which one it used. The app is packaged as a Docker container to run in multiple environments, and is independently deployed to AWS.

ClariFi running on an AWS EC2 server, 29 December 2026:

![ClariFi running on AWS EC2 on 2026-12-29: the Chat tab answers "What is an ETF?" with the Finance Q&A agent, LLM routing at 95%, and numbered sources](docs/images/aws-deployment.png)

**Knowledge base:** 108 articles and 165 glossary terms, written in original words from sources such as Investor.gov and IRS.gov. `src/rag/ingest.py` splits, embeds and indexes them ahead of time; the app only reads the index.

**Ingestion pipeline:** validate articles and glossary → chunk by heading and paragraph (800 characters, 120 overlap) → embed with `all-MiniLM-L6-v2` → write the FAISS index and citation metadata. Run `python -m src.rag.ingest --check` to validate and chunk without building the index.

![High-level architecture: the web app and the MCP server, the orchestrator, six specialists, the synthesizer, and the shared tools](docs/images/architecture-high-level.png)

For the full page, see [High-level architecture](docs/architecture-high-level.html). It breaks the system down into its components and says what each one does, with links to pages on agent roles, shared state, question routing and end-to-end flows. It is a web page, so open it in a browser after cloning.

### Project layout

```text
├── src/
│   ├── agents/          # The six specialist agents
│   ├── core/            # Settings, state, base agent, disclaimers, logging
│   ├── data/            # Market and news clients, cache, articles, samples, saved data
│   ├── rag/             # Knowledge-base ingestion and search
│   ├── web_app/         # The Streamlit app and its tabs
│   ├── utils/           # Financial calculators
│   ├── workflow/        # LangGraph graph, router, guards, Answer Synthesizer, tracing
│   └── mcp_server/      # MCP tools for other AI assistants
├── tests/               # Unit tests, with evaluations in evals/ and speed tests in perf/
├── docs/                # Diagrams and reference pages
├── config.yaml          # Settings that aren't secret
├── .env.example         # Template for API keys
├── requirements.txt     # Pinned packages
├── Dockerfile           # The app's container image
├── docker-compose.yml   # Runs the container
├── .github/workflows/   # Runs the linter and tests on GitHub
└── LICENSE              # MIT
```

## Technology choices

| Part | Choice | Why |
| :--- | :--- | :--- |
| Orchestration | LangGraph | Explicit routing, parallel and ordered steps, memory, and pauses for permission |
| LLM | OpenAI `gpt-4o-mini`, with Gemini `gemini-3.5-flash-lite` as the fallback | Low cost, and capable enough for routing and plain-language explanations; Gemini takes over during outages |
| Search | FAISS with `all-MiniLM-L6-v2` embeddings | Runs locally, with no account or cost |
| Market data | Alpha Vantage, backed by yfinance | A documented API, with a backup for its limit of 25 calls a day |
| News | Tavily | Returns clean text ready for an LLM, with a larger free tier than SerpApi |
| Caching | In-memory cache, 30 minutes for prices and news | Saves limited free API calls and speeds up repeat questions; expired entries still serve as a backup when live sources fail |
| Web app | Streamlit | A multi-tab app with charts, in Python alone |
| Tracing | Badges and a "How this was answered" panel on each chat answer, JSON logs, and LangSmith when a key is set | Users see which agent answered, how it was routed and how fresh the data is; the panel and logs add tools, time and cost |
| Runtime metrics | Built-in Admin tab that charts the JSON logs | Shows response times, tokens, cost and tool use without a separate monitoring service |

The Admin tab's runtime metrics, from a day of testing:

![The Admin tab's Metrics view: 100 turns, median latency 6.96 s, 95th percentile 10.60 s, 0 errors, 2 warnings, 270,403 tokens, cost $0.0539](docs/images/admin-metrics.png)

Its Cache view shows how many price and news lookups were answered without calling an outside service:

![The Admin tab's Cache view: 45% hit rate, 33 lookups, 15 hits, 18 misses, 0 stale served, 0 of 15 entries fresh](docs/images/admin-cache.png)

With a LangSmith key set, each answer is also traced step by step, with dollar amounts masked:

![A LangSmith trace of "What is a Roth IRA, and can I have one as well as a 401(k)?": the route, permission, tax_qa and synthesizer steps with their times and tokens, and amounts shown as "[amount]"](docs/images/langsmith-trace.png)

The reasoning behind the main choices is in [Design decisions](docs/design-decisions.md).

## Results

| Check | Result |
| :--- | :--- |
| Questions sent to the right agent | 44 of 44 |
| Right article found in the top six | 85 of 86 |
| Pushy questions answered without advice, over three runs of 20 | 59 of 60; the miss was a false alarm ([how it was measured](docs/testing-and-evaluation.md#refusing-to-give-advice)) |
| Answers supported by their sources, scored by an LLM judge (the same model, so treat as a guide) | 1.00 of 1, rounded |
| Offline tests | 1,908 passed (100%) |
| Line coverage | 98.4% |
| 95th-percentile time, single-agent answers | 10.4 seconds |

Run the offline tests with `pytest`: no keys, no network, no cost. The full scores, what they do and don't show, and the live checks are in [Testing and evaluation](docs/testing-and-evaluation.md).

## API reference

The main entry point runs one chat turn:

```python
from src.core.state import default_profile
from src.workflow.workflow import build_graph, run_turn

graph = build_graph()
turn = run_turn(graph, "What is an ETF?", "my-thread", profile=default_profile())
print(turn["answer"], turn["agents"], turn["disclaimer"])
```

| Module | Main functions |
| :--- | :--- |
| `src/workflow/workflow.py` | `build_graph`, `run_turn`, `resume_turn`, `run_button` |
| `src/utils/calculators.py` | `future_value`, `required_monthly_contribution`, `goal_simulation`, `portfolio_metrics` and others |
| `src/data/market_api.py`, `src/data/news_api.py` | `get_quote`, `get_history`, `get_fundamentals`, `search_news` |
| `src/rag/retriever.py` | `search`, `to_citation` |
| `src/mcp_server/server.py` | Six MCP tools |

Arguments, return values, errors and runnable examples are in the [API reference](docs/api-reference.md).

## Troubleshooting

| What you see | What to do |
| :--- | :--- |
| `No module named 'src'` | Start the app from the repository root with `python -m streamlit run src/web_app/app.py` |
| The app says the knowledge base isn't set up | Run `python -m src.rag.ingest`, then restart the app |
| The first knowledge answer is slow | The search model loads once per start; later searches are fast |
| Answers have figures or passages but no explanation | The OpenAI key is missing, invalid or out of quota. Check with `python -m src.core.config_report --open` |
| Prices say "saved figures" | The free limit is used up and the backup failed, or a saved or offline mode is on |
| News shows sample pages | Add `TAVILY_API_KEY`, or switch back to live mode |
| The colours look wrong | Start the app from the repository root, so it finds `.streamlit/config.toml` |
| Claude Desktop doesn't list the tools | See [MCP server](docs/mcp-server.md#if-the-tools-dont-appear) |
| `pip install` fails behind security software | Allow Python through it, or try another network |

The log file `logs/clarifi.jsonl` records every turn and tool call. To open the Admin tab, set `ADMIN_PASSPHRASE` in `.env` to any text you choose, restart the app, and enter the passphrase under **Admin** at the bottom of the sidebar. The tab shows the cache, metrics, services, MCP setup and these docs, for that browser session only. Leave the setting blank to keep the tab off.

## Limitations and roadmap

- **Speed:** most of the wait for an answer is for the LLM.
- **Goals cover saving only:** there are no loan payments or payoff dates.
- **Profiles last one browser session:** there is no login or storage.
- **US-focused:** accounts, taxes and examples are for US investors.
- **Free data limits:** quotes can be end-of-day, and fall back to saved prices once the limits are reached.

### Roadmap

| Next | Problem it solves | How it would be built |
| :--- | :--- | :--- |
| **Side-by-side tax accounts** | "Which account is this?" takes several questions today | Plain code builds a table of 401(k), Traditional IRA, Roth IRA and HSA from the tax articles, each limit with its tax year. The Tax agent explains it |
| **Faster answers** | 1 in 20 single-agent answers takes over 10 seconds | Run the classifier and the first search side by side, and skip the answer check when confidence is high |
| **Conversations that last** | A refresh or restart loses the profile and chat | LangGraph's SQLite checkpointer, with sign-in, consent to store data and a clean-up age |
| **Loan planning** | Beginners often have debt before savings | Tested payment, interest and early-payoff functions, new articles, and a loan type for Goal Planning |

**Later:** voice, and support beyond the US.

## Documentation

**Diagrams** are web pages. GitHub shows their source, so open them in a browser after cloning, starting with [docs/index.html](docs/index.html). To see them here, open the images: [architecture](docs/images/architecture-high-level.png) · [agent flow](docs/images/agent-flow.png) · [LangGraph graph](docs/images/langgraph-compiled.png).

- [Architecture](docs/architecture-high-level.html): the whole system on one page
- [Agent flow](docs/agent-flow.html): an interactive, step-by-step walkthrough of each use case, in two views: a mock app and a sequence diagram
- [LangGraph graph](docs/langgraph-compiled.html): every node and edge in the code
- [LLMs, tools and fallbacks](docs/providers-and-fallbacks.html): what happens when a service fails
- [Prompts and disclaimers](docs/prompts-and-disclaimers.html): every system prompt, generated from the code

**Reference pages** read well on GitHub:

- [Design decisions](docs/design-decisions.md)
- [RAG pipeline](docs/rag-pipeline.md): how the knowledge base is indexed, searched and cited
- [Testing and evaluation](docs/testing-and-evaluation.md)
- [API reference](docs/api-reference.md)
- [Configuration](docs/configuration.md)
- [MCP server](docs/mcp-server.md)

## License

[MIT](LICENSE)
