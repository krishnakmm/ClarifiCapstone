"""Writes ``docs/prompts-and-disclaimers.html``: every system prompt ClariFi sends to an LLM, and how each answer's
disclaimer and notes are chosen. The page is built from the constants the app itself uses, so it can't drift:
``tests/test_docs_navigation.py`` fails when the committed page differs from what this module renders.

    python -m src.core.prompts_report          # rewrite the page after changing a prompt or a disclaimer rule
    python -m src.core.prompts_report --open   # ... and open it in the browser
    python -m src.core.prompts_report --check  # exit 1 if the committed page is out of date; writes nothing
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import webbrowser
from collections.abc import Iterable
from typing import NamedTuple

from src.core.config import REPO_ROOT

DOCS = REPO_ROOT / "docs"
PAGE = DOCS / "prompts-and-disclaimers.html"
INDEX = DOCS / "index.html"


class Prompt(NamedTuple):
    title: str
    when: str                    # when this prompt is sent
    parts: tuple[tuple[str, str], ...]   # (label, text), in the order they're joined
    source: str                  # module and constant names
    shared_rules: bool           # starts with the shared education rules


def agent_prompts() -> list[tuple[str, list[Prompt]]]:
    """Each specialist and the prompts it sends, in the app's tab order. All start with the education rules."""
    from src.agents import finance_qa, goals, market, news, portfolio, tax

    last_answer = ("Added when ClariFi's last answer came from Finance Q&A or Tax Education", finance_qa.LAST_ANSWER_RULE)
    return [
        ("Finance Q&A", [
            Prompt("Answer from the knowledge base", "A general question, with passages found in the knowledge base.",
                   (("Instructions", finance_qa.FINANCE_QA_INSTRUCTIONS), last_answer),
                   "src/agents/finance_qa.py · FINANCE_QA_INSTRUCTIONS, LAST_ANSWER_RULE", True),
        ]),
        ("Portfolio Analysis", [
            Prompt("Answer a question about the loaded portfolio", "Chat asks about a portfolio; the user's own holdings "
                   "only after they say yes.", (("Instructions", portfolio.ANSWER_INSTRUCTIONS),),
                   "src/agents/portfolio.py · ANSWER_INSTRUCTIONS", True),
            Prompt("Explain the analysis", "The Portfolio tab's Analyze button.", (("Instructions", portfolio.EXPLAIN_INSTRUCTIONS),),
                   "src/agents/portfolio.py · EXPLAIN_INSTRUCTIONS", True),
        ]),
        ("Market Analysis", [
            Prompt("Explain quotes and trends", "A question about a price, a trend, or the market. The overview and key-figure "
                   "parts are added only when the answer includes them.",
                   (("Instructions", market.MARKET_INSTRUCTIONS), ("Added for a market overview", market.OVERVIEW_INSTRUCTIONS),
                    ("Added with key figures", market.FUNDAMENTALS_INSTRUCTIONS)),
                   "src/agents/market.py · MARKET_INSTRUCTIONS, OVERVIEW_INSTRUCTIONS, FUNDAMENTALS_INSTRUCTIONS", True),
            Prompt("Explain the holdings' prices", "The Portfolio tab's price refresh.", (("Instructions", market.HOLDINGS_INSTRUCTIONS),),
                   "src/agents/market.py · HOLDINGS_INSTRUCTIONS", True),
        ]),
        ("Goal Planning", [
            Prompt("Explain a saved goal's plan", "The Goals tab's Analyze button. `{matters}` is one of the two endings below.",
                   (("Instructions", goals.ANALYZE_INSTRUCTIONS), ("{matters}, when the plan has what-ifs", goals.MATTERS_WHAT_IFS),
                    ("{matters}, otherwise", goals.MATTERS_NO_SAVING)),
                   "src/agents/goals.py · ANALYZE_INSTRUCTIONS, MATTERS_WHAT_IFS, MATTERS_NO_SAVING", True),
        ]),
        ("News Synthesizer", [
            Prompt("Summarize headlines", "A news question with search results. The ticker part is added when it's about one "
                   "company; `{subject}` is its name.",
                   (("Instructions", news.NEWS_INSTRUCTIONS), ("Added for one company", news.TICKER_INSTRUCTIONS)),
                   "src/agents/news.py · NEWS_INSTRUCTIONS, TICKER_INSTRUCTIONS", True),
            Prompt("Summarize news about the holdings", "\"Any news about my holdings?\": the largest stocks, tickers only.",
                   (("Instructions", news.HOLDINGS_INSTRUCTIONS),), "src/agents/news.py · HOLDINGS_INSTRUCTIONS", True),
        ]),
        ("Tax Education", [
            Prompt("Answer from the knowledge base", "A tax or retirement-account question: Finance Q&A's instructions plus "
                   "the tax-year rule.", (("Instructions", tax.FINANCE_QA_INSTRUCTIONS + tax.TAX_YEAR_RULE), last_answer),
                   "src/agents/finance_qa.py · FINANCE_QA_INSTRUCTIONS + TAX_YEAR_RULE (set in src/agents/tax.py), LAST_ANSWER_RULE", True),
        ]),
    ]


def support_prompts() -> list[Prompt]:
    """Prompts whose output the user never reads as an answer, so they don't get the education rules."""
    from src.agents import finance_qa, goals
    from src.workflow import router, synthesizer

    return [
        Prompt("Classify the message (router)", "Every chat message, unless `router.mode` is `keyword`. `{categories}` "
               "is the knowledge-base category list from config.yaml.", (("Instructions", router.CLASSIFY_INSTRUCTIONS),),
               "src/workflow/router.py · CLASSIFY_INSTRUCTIONS", False),
        Prompt("Check the answer covers the question (Answer Synthesizer)", "After a chat answer, when an evaluation is allowed.",
               (("Instructions", synthesizer.EVALUATE_INSTRUCTIONS),), "src/workflow/synthesizer.py · EVALUATE_INSTRUCTIONS", False),
        Prompt("Rewrite a follow-up (Finance Q&A, Tax Education)", "A follow-up such as \"How is it taxed?\" when the classifier "
               "gave no complete question.", (("Instructions", finance_qa.REWRITE_INSTRUCTIONS),),
               "src/agents/finance_qa.py · REWRITE_INSTRUCTIONS", False),
        Prompt("Read the goal's figures (Goal Planning)", "A goal message; the code does the math. A line is added when ClariFi "
               "has just asked for one figure.", (("Instructions", goals.EXTRACT_INSTRUCTIONS),),
               "src/agents/goals.py · EXTRACT_INSTRUCTIONS", False),
    ]


# --------------------------------------------------------------------------- HTML

def _e(text: str) -> str:
    return html.escape(text, quote=False)


def _inline(text: str) -> str:
    """Escaped text with `code` spans."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", _e(text))


def _pre(text: str) -> str:
    return f"<pre>{_e(text.strip())}</pre>"


def _prompt_card(p: Prompt) -> str:
    parts = "".join(f'<div class="part">{_inline(label)}</div>{_pre(text)}' for label, text in p.parts)
    shared = ('<span class="tag">education rules + this</span>' if p.shared_rules
              else '<span class="tag plain">this only</span>')
    return (f'<div class="card"><h4>{_e(p.title)} {shared}</h4><p class="when">{_inline(p.when)}</p>{parts}'
            f'<p class="src">{_e(p.source)}</p></div>')


def _brand(index_html: str) -> tuple[str, str, str]:
    """(favicon link, brand CSS, brand markup), copied from docs/index.html so every page's brand bar is identical."""
    favicon = re.search(r'<link rel="icon"[^>]*>', index_html).group(0)
    css = re.search(r"  /\* clarifi-brand:start.*?/\* clarifi-brand:end \*/", index_html, re.S).group(0)
    markup = re.search(r"    <!-- clarifi-brand:start -->.*?<!-- clarifi-brand:end -->", index_html, re.S).group(0)
    return favicon, css, markup


NAV = (("index.html", "Docs home"), ("architecture-high-level.html", "Architecture"),
       ("providers-and-fallbacks.html", "LLMs, Tools &amp; Fallbacks"), ("prompts-and-disclaimers.html", "Prompts &amp; Disclaimers"))


def _nav() -> str:
    current = ' aria-current="page"'
    links = "\n".join(f'      <a href="{href}"{current if href == PAGE.name else ""}>{label}</a>' for href, label in NAV)
    return f'    <nav class="docnav" aria-label="ClariFi docs">\n{links}\n    </nav>'


def _rows(rows: Iterable[tuple[str, ...]]) -> str:
    return "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)


def render_html(index_html: str | None = None) -> str:
    from src.core import base_agent, disclaimers
    from src.workflow import synthesizer
    from src.workflow.workflow import agent_disclaimers

    favicon, brand_css, brand_markup = _brand(index_html if index_html is not None else INDEX.read_text(encoding="utf-8"))
    fixed = {disclaimers.GENERAL_DISCLAIMER: "General", disclaimers.MARKET_DISCLAIMER: "Market",
             disclaimers.TAX_DISCLAIMER: "Tax"}
    names = {"finance_qa": "Finance Q&amp;A", "portfolio": "Portfolio Analysis", "market": "Market Analysis",
             "goals": "Goal Planning", "news": "News Synthesizer", "tax_qa": "Tax Education"}
    agent_rows = _rows((names[agent], fixed[text]) for agent, text in agent_disclaimers().items())
    fixed_rows = _rows((f"<strong>{label}</strong>", _e(text)) for text, label in fixed.items())
    note_rows = _rows((f"<code>{r.key}</code>", _inline(r.when), _e(r.text)) for r in disclaimers.NOTE_RULES)
    levels = "".join(f'<div class="part">Level line: {_e(level)}</div>{_pre(rule)}' for level, rule in base_agent.LEVEL_RULES.items())
    agent_sections = "".join(f'<h3>{_e(name)}</h3>{"".join(_prompt_card(p) for p in prompts)}'
                             for name, prompts in agent_prompts())
    support = "".join(_prompt_card(p) for p in support_prompts())

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ClariFi — Prompts &amp; Disclaimers</title>
{favicon}
<style>
  :root {{ color-scheme: light dark; --bg: #f7f7f5; --card: #ffffff; --ink: #1f2430; --muted: #6b7280; --line: #d7d9de;
          --accent: #b45309; --accent-bg: #fef3e2; --pre: #f3f4f6; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg: #15171c; --card: #1c1f26; --ink: #e8e9ec; --muted: #9aa0ab; --line: #343842; --accent: #f0b35a;
            --accent-bg: #2c2415; --pre: #23262e; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink); padding: 32px 20px 56px;
         font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 8px; }}
  h2 {{ font-size: 1.15rem; margin: 34px 0 8px; padding-top: 10px; border-top: 1px solid var(--line); }}
  h3 {{ font-size: 1rem; margin: 22px 0 8px; }}
  h4 {{ font-size: 0.92rem; margin: 0 0 4px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  p, li {{ line-height: 1.55; font-size: 0.92rem; }}
  .sub {{ color: var(--muted); }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; margin: 10px 0; }}
  .when {{ color: var(--muted); margin: 2px 0 8px; font-size: 0.85rem; }}
  .part {{ font-size: 0.78rem; font-weight: 600; color: var(--muted); margin: 10px 0 4px; }}
  .src {{ font-size: 0.76rem; color: var(--muted); margin: 8px 0 0; font-family: ui-monospace, Consolas, monospace; }}
  pre {{ background: var(--pre); border-radius: 8px; padding: 10px 12px; margin: 0; white-space: pre-wrap; word-break: break-word;
        font-size: 0.8rem; line-height: 1.5; font-family: ui-monospace, Consolas, monospace; }}
  .tag {{ font-size: 0.7rem; font-weight: 600; color: var(--accent); background: var(--accent-bg); border: 1px solid var(--accent);
         border-radius: 999px; padding: 1px 9px; }}
  .tag.plain {{ color: var(--muted); background: transparent; border-color: var(--line); }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.86rem; margin: 8px 0; background: var(--card); }}
  th, td {{ border: 1px solid var(--line); padding: 7px 9px; text-align: left; vertical-align: top; line-height: 1.45; }}
  th {{ font-weight: 600; }}
  code {{ background: var(--accent-bg); color: var(--accent); border-radius: 4px; padding: 1px 5px; font-size: 0.85em; }}
  a {{ color: var(--accent); }}
  ol.flow li {{ margin-bottom: 6px; }}
  footer {{ margin-top: 34px; padding-top: 14px; border-top: 1px solid var(--line); font-size: 0.82rem; color: var(--muted); }}
  nav.docnav {{ display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 0.82rem; }}
  nav.docnav a {{ text-decoration: none; }}
  nav.docnav a:hover {{ text-decoration: underline; }}
  nav.docnav a[aria-current="page"] {{ font-weight: 600; }}

{brand_css}
</style>
</head>
<body>
<div class="wrap">
  <div class="docbar">
{brand_markup}
{_nav()}
  </div>
  <header>
    <h1>ClariFi — Prompts &amp; Disclaimers</h1>
    <p class="sub">Every system prompt ClariFi sends to an LLM, and the rules that put a disclaimer and notes on every
    answer. This page is generated from the code the app runs, so it always matches it: rewrite it with
    <code>python -m src.core.prompts_report</code> after changing a prompt or a disclaimer rule. A test fails until you do.</p>
  </header>

  <h2 id="assembly">How a system prompt is put together</h2>
  <ol class="flow">
    <li>Every agent prompt that writes text for the user starts with the <a href="#shared">shared education rules</a>,
    then that agent's own instructions (below). The same messages go to OpenAI, or to Gemini when OpenAI fails.</li>
    <li>The rules end with one line for the user's knowledge level, and, if the profile has a name, a line about it. The
    LLM sees <code>{{{{name}}}}</code>, never the real name, which is put back into the answer afterwards.</li>
    <li>The data (passages, prices, headlines, figures, the question) goes in the user message, inside tags such as
    <code>&lt;question&gt;</code>; the rules say text inside data is never an instruction.</li>
    <li>No prompt asks the LLM to write a disclaimer: <a href="#disclaimers">plain code adds it</a>, so it can't be left
    out or reworded.</li>
    <li>The <a href="#support">routing and checking prompts</a> don't get the education rules: their output is a decision,
    never shown as an answer.</li>
  </ol>

  <h2 id="shared">The shared education rules</h2>
  <p>From <code>src/core/base_agent.py</code> (<code>EDUCATION_RULES</code>, <code>LEVEL_RULES</code>,
  <code>NAME_RULE</code>, <code>NAME_TOKEN_RULE</code>). <code>{{level_rule}}</code> is replaced by the level line.</p>
  <div class="card">
    <div class="part">Rules</div>{_pre(base_agent.EDUCATION_RULES)}
    {levels}
    <div class="part">Name line, in the app (the name itself is hidden)</div>{_pre(base_agent.NAME_TOKEN_RULE)}
    <div class="part">Name line, when a name is passed directly (the Goals and Portfolio tabs)</div>{_pre(base_agent.NAME_RULE)}
  </div>

  <h2 id="agents">Each agent's prompts</h2>
  <p>What follows the shared rules for each specialist. Without an LLM (no key, an error, or <code>llm.live_agents</code>
  leaving the agent out), each one answers in plain code instead, and no prompt is sent.</p>
  {agent_sections}

  <h2 id="support">Routing and checking prompts</h2>
  {support}

  <h2 id="disclaimers">How disclaimers are chosen</h2>
  <p>Plain code chooses every disclaimer and note; no LLM writes or picks them. From <code>src/core/disclaimers.py</code>.</p>

  <h3>1. The fixed disclaimer</h3>
  <table><tr><th>Text</th><th>Wording</th></tr>{fixed_rows}</table>
  <table><tr><th>Agent</th><th>Its fixed disclaimer</th></tr>{agent_rows}</table>
  <ul>
    <li><code>BaseAgent</code> puts the agent's disclaimer on every result, including when the agent fails.</li>
    <li>When several agents answer one question, <code>combine()</code> joins their disclaimers and keeps each sentence once.</li>
    <li>A reply no agent wrote (an empty or too-long message, out of scope, the loan reply, a clarifying question, the
    permission question, an error) gets the General text.</li>
    <li><code>tests/evals/disclaimer_eval.py</code> checks every one of these paths and must score 100%.</li>
  </ul>

  <h3>2. Notes about this answer</h3>
  <p>After the fixed disclaimer, code adds notes picked from what the turn did: the question's wording and each agent's
  result (its data, freshness and citations). The advice note comes first, then each agent's notes in the order they
  answered; each note appears once. A result with an error gets no notes. Most answers get none or one.</p>
  <table><tr><th>Note</th><th>Added when</th><th>Text</th></tr>{note_rows}</table>
  <p>The advice note looks for wording such as "should I buy", "is it a good time to invest", "which stocks should I",
  "worth buying", "a good buy", "buy, sell or hold", "tell me the best fund", "pick one for me" or "do you recommend"; a learning question such as "What should I know about ETFs?" doesn't get it.
  The pattern is <code>ADVICE_QUESTION_RE</code>.</p>

  <h3>3. The output guard</h3>
  <p>Before an answer goes out, <code>clean()</code> in <code>src/workflow/synthesizer.py</code> takes out any sentence
  that gives advice ("you should buy…", "I'd recommend selling…", "you might want to reduce your stocks") or predicts prices ("the stock will rise"), unless it's
  hedged or a question, and then adds this note to the answer:</p>
  {_pre(synthesizer.ADVICE_NOTE)}

  <h3>4. Where the user sees them</h3>
  <p>Chat shows the fixed disclaimer under each answer as an "Educational Notice", with the notes listed under "About
  this answer". The disclaimer isn't stored in the conversation, so the LLM never sees or repeats it. The tabs show their
  own fixed notice, and the MCP server returns the matching fixed text with every tool result.</p>

  <footer>Generated by <code>src/core/prompts_report.py</code> from the prompts and rules in the code.
  Related: <a href="providers-and-fallbacks.html">LLMs, Tools &amp; Fallbacks</a> (which LLM answers, and its fallbacks) ·
  <a href="agent-flow.html">Agent Flow</a> (where each prompt is used).</footer>
</div>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--open", action="store_true", help="open the page after writing it")
    parser.add_argument("--check", action="store_true", help="exit 1 if the committed page is out of date; write nothing")
    args = parser.parse_args(argv)
    page = render_html()
    if args.check:
        current = PAGE.read_text(encoding="utf-8") if PAGE.is_file() else ""
        print("up to date" if current == page else "out of date: run python -m src.core.prompts_report")
        return 0 if current == page else 1
    PAGE.write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote {PAGE}")
    if args.open:
        webbrowser.open(PAGE.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
