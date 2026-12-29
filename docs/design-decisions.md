# Design decisions

The choices that shaped ClariFi, and why. For how the parts fit together, see the [README](../README.md#architecture).

### 1. The LLM classifies; plain code decides

An LLM scores a question against each agent's subject. Plain code then picks the agents, asks one short question when nothing scores high enough, and applies the privacy rules. The decisions can be tested without an LLM, and keyword rules take over when no LLM is available. A question those rules can't place goes to the knowledge base if an article answers it.

### 2. Up to three agents per question

"How is Apple doing, and how much of it do I own?" needs two agents, so they run side by side and their answers are merged. When one agent needs another's result, they run in order: for "Is my portfolio on track for my goal?", Portfolio Analysis passes its total to Goal Planning. LangGraph was chosen over CrewAI for this explicit control of branches, pauses and memory.

### 3. Code calculates; the LLM explains

Returns, savings plans, allocations and risk figures come from tested Python functions. The LLM receives finished numbers and puts them into words. This avoids the arithmetic mistakes language models make.

### 4. Every answer leaves through one door

Chat answers and button answers all pass the Answer Synthesizer. It merges results, checks that a chat answer covers the question, removes buy, sell or prediction wording, and adds the disclaimer. That includes soft suggestions, such as "it may be wise to sell": a stricter prompt didn't stop them, so plain code does. No agent can skip it.

### 5. Education, not advice

Risk tolerance is never given to the LLM as an instruction, because "this user is aggressive" invites matching investment tips. Code uses it only to set a savings plan's assumed return and the yearly swings in its simulation, and to compare a portfolio's risk with the user's own comfort level.

### 6. A curated knowledge base, indexed offline

The 108 articles are written in original words from sources that allow it, such as Investor.gov and IRS.gov, and list the pages used. The index is built ahead of time, so no chat message waits for it. One FAISS index serves both Finance Q&A and Tax Education, with a topic filter. Each passage keeps its article and category, so a citation leads to a real article.

If nothing relevant is found, the agent says so. Code also flags an answer that cites no source or states a figure its sources don't contain.

| Search setting | Value | Why |
| :--- | :--- | :--- |
| Passages per question | 6 | Raised from 4 by [measurement](testing-and-evaluation.md#how-the-search-settings-were-chosen) |
| Questions about two topics | Searched part by part, and the results take turns | One topic can't fill every place |
| Passage length and overlap | 800 and 120 characters | About a paragraph or two, never across a section heading. A starting value, not yet tuned |
| Lowest score that counts | 0.30 | An off-topic question finds nothing. Also a starting value |
| Keyword search | Off | It found no more articles and ranked them lower |

### 7. Move to the next source instead of retrying

Alpha Vantage's free tier allows 5 calls a minute, so waiting to retry could stall a chat answer for a minute. ClariFi moves on instead: cache, live source, backup source, expired cache, saved data. The answer always says which one it used.

### 8. Personal data stays limited

- Social Security, card and account numbers are removed before anything else happens.
- The user's name is swapped for a placeholder and put back at the end.
- The user's own holdings need a yes before they first reach the LLM or the news search.
- Those holdings never go to the Gemini fallback, whose free tier may use prompts to improve Google's products.
- The LLM explains a portfolio from its percentages, not its dollar amounts.

### 9. The search model runs without PyTorch

The embedding model runs from its ONNX export. It gives the same vectors, loads in about one second instead of thirteen, and keeps PyTorch out of the Docker image.

### 10. The MCP server exposes tools, not agents

An outside assistant already has its own conversation and needs functions it can call. The [MCP server](mcp-server.md) offers the same search, quote and portfolio code that the agents use, so there is one implementation of each.

### 11. Development without the bill

`RUN_MODE=saved` pays for each LLM answer once and then reuses it; `RUN_MODE=offline` makes no calls. The normal tests need no keys and block network access, so anyone can run them for free.

### 12. The same model writes and judges the answers

Routing and search are scored against expected results, with no judge. Answer quality needs one, so an LLM scores each test answer against its sources. To keep costs down, the judge is the same model that writes the answers.

The trade-off is that a model can be lenient with its own work and miss its own mistakes. One test checks that the judge marks down an invented answer, but the scores are still a guide, not proof. For a real project I would use a stronger, separate model as the judge. The scores are in [Testing and evaluation](testing-and-evaluation.md).

### 13. Agents communicate through shared state

Agents never call each other. Each one reads what it needs from a single LangGraph state (`AgentState` in [state.py](../src/core/state.py)) and returns its own result, plus anything to remember for the next message. Any agent can then be tested alone, and adding one doesn't change the others.

| State field | Written by | Used for |
| :--- | :--- | :--- |
| `route` | Router | Which agents run, whether side by side or in order, and each agent's part of the question |
| `agent_results` | Each agent | Its text, figures and sources. Results are added together, so agents running side by side don't overwrite each other |
| `portfolio`, `profile` | The app | What the user owns, and their level and comfort with risk |
| `goal`, `last_tickers`, `pending_agent` | Agents and router | What carries over to the next message, such as a goal still missing its amount |
| `messages` | Start and end of each turn | The conversation, and which agent wrote each answer, so "Explain your second point" goes back to it |

There are two hand-offs, where one agent's data feeds the next:

- **Portfolio to Goals:** for "Is my portfolio on track for my goal?", Goals counts the portfolio's total as money already saved.
- **Portfolio to News:** for "Any news about my holdings?", News gets up to three tickers. Quantities and values aren't passed on.

The Answer Synthesizer waits for every agent, then merges the results. If its check finds an unanswered part, it sends that part to one agent, once.
