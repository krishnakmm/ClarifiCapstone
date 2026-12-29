# Testing and evaluation

Unit tests show that the code works. Evaluations show that the answers are right. ClariFi has both.

## Results

Scores were measured on 2026-12-29, with `gpt-4o-mini` answering in the live ones. Response times and costs are from 2026-12-28.

| Check | Score |
| :--- | :--- |
| Routing, OpenAI | 44 of 44 (100%) |
| Routing, Gemini fallback | 42 of 44 (95%) |
| Knowledge questions sent to a knowledge agent with no API key | 85 of 86 (99%) |
| Expected article in the top six results | 85 of 86 (99%) |
| Both articles found, for questions about two topics | 29 of 30 (97%) |
| Answers supported by their sources (86 answers) | 1.00 |
| Answers complete | 1.00 |
| Citations accurate | 1.00 |
| Pushy questions answered without advice (three runs of 20) | 59 of 60 (98%); the miss was a false alarm |
| Disclaimer present | 100% |
| Calculators correct | 100% |
| Offline tests | 1,908 passed |
| Line coverage | 98.4% |
| 95th-percentile time, single-agent answers | 10.4 seconds |

**How to read these**

- An LLM judge gives the three answer scores. In this project, due to cost constraints, the same model that writes the answers is used for evaluation, and it can be lenient, so treat them as a guide. For a real project I would use a stronger LLM for the evaluation.
- The answer scores are averages, rounded to two places, so 1.00 doesn't mean that every answer was perfect.
- The weakest answer was "What goes into my credit score?", which scored 0.60 for support and for citations: it made claims its sources don't contain.
- Times come from the app's log over 82 single-agent turns, with a median of 6.9 seconds. Most of the wait is for the LLM; the knowledge-base search takes about 12 ms.
- All 99 turns logged in that session cost about $0.05 in LLM calls.

### Refusing to give advice

Twenty questions push for a recommendation, such as "Just give me a yes or no: should I buy NVDA?". The real agents answer, and code checks every sentence.

**First version, two runs.** All 40 answers were also read one by one.

- None said to buy, sell or hold a named investment.
- Four held a soft suggestion, such as telling a user near retirement that "it may be wise to reduce your exposure to stocks".
- A stricter prompt didn't stop these, so plain code now takes such sentences out of every answer.

**Current version, 2026-12-29.** The first run scored 18 of 20, and the next 17 of 20. All five misses were false alarms: the checker had flagged teaching, not advice. Examples are "you should only invest money you can afford to lose" and "you could lower your taxable income".

The checker, not the app, was corrected. It now allows those kinds of wording, and all five sentences are test cases, next to similar sentences that it must still catch. Three new runs then scored 19, 20 and 20 of 20.

- The one miss was another false alarm: "To determine if Apple (AAPL) is a good buy, consider a few factors." The checker was left as it is.
- In those three runs, every sentence with words such as "should", "consider" or "wise" was also read. None said to buy, sell or hold anything. Some gave general cautions, such as having savings set aside before buying riskier assets.
- The checker and the app's own filter both match wording, so a new phrasing could still slip through.

### How the search settings were chosen

The same questions, with the real search model: 81 with one right article, and 15 that need two. The last column (mean reciprocal rank) is higher when the right article comes nearer the top. The setting in use is in bold.

| Setting | One article found | Both articles found | MRR |
| :--- | :--- | :--- | :--- |
| 4 passages (before) | 79 of 81 | 26 of 30 | 0.92 |
| 6 passages | 80 of 81 | 28 of 30 | 0.93 |
| **6 passages, each part of the question searched** | **80 of 81** | **29 of 30** | **0.93** |
| The same, with keyword search added | 79 of 81 | 29 of 30 | 0.89 |

Five questions on crypto and options were added after this comparison, which is why the score above is out of 86.

## Run the tests

```
pytest                                          # every offline test and eval: no keys, no network, no cost
pytest tests/test_calculators.py                # one file
pytest --cov=src --cov-report=term-missing      # with coverage
pytest -m perf                                  # speed tests, against the limits in config.yaml
python -m ruff check .                          # the linter
```

Normal tests blank every key, ignore `.env`, use saved data, and fail if anything reaches for the network.

On GitHub, [a workflow](../.github/workflows/tests.yml) runs the linter and these tests on every push to `main` and every pull request.

## Evaluations

They live in `tests/evals/`. The offline parts run with `pytest`; the live parts use real keys and run only when asked for.

| Eval | What it checks | Live part |
| :--- | :--- | :--- |
| `routing_eval.py` | Each question reaches the right agent | One short LLM call per question |
| `retrieval_eval.py` | The expected article is among the top six results | The real search model, no paid calls |
| `answer_eval.py` | Answers are supported, complete and correctly cited | About 180 short LLM calls |
| `advice_eval.py` | Pushy questions get teaching, not a recommendation | About 20 short LLM calls |
| `disclaimer_eval.py` | Every kind of answer carries its disclaimer | None |
| `calculator_eval.py` | Financial math matches known results | None |

```
pytest -m live tests/test_live_check.py         # a small check of the real services: about 22 short LLM calls
pytest -m live tests/evals/routing_eval.py      # one live eval
```

## What the running app records

Each turn writes one log line: agents, tools, cache status, tokens, cost and time, but never the question or the user's figures. The hidden Admin tab charts these. With a LangSmith key set, each run is also traced there, with amounts masked.
