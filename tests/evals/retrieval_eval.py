"""Retrieval eval: does the right curated article come back for a beginner's question?

Each case is a question and the id of the article that answers it. A case passes when that article is among
the top ``rag.top_k`` results, with no filter. Glossary terms take places in those results too, but the rank
counts articles only, since a definition ahead of the article helps rather than misses. Besides that hit rate,
the eval reports:

* **MRR** (mean reciprocal rank): 1 when the article comes first among the articles, 1/2 when second, and so
  on, 0 when missing.
* **glossary terms**: how many of the top results are glossary terms, on average.
* **distinct articles**: how many different articles the top results come from, on average.
* **multi-article recall**: for questions that need two articles (``MULTI_CASES``), the share of them found.

Two runs share the cases:

* **offline** (default suite): the committed articles indexed with the bag-of-words stand-in embedder from
  ``tests/test_rag.py`` (the ``kb_index`` fixture). It checks that the cases still point at real articles and
  that ingestion → index → retrieval works end to end on the real content. Word overlap is a weaker signal than
  meaning, so its bar is lower.
* **live** (``pytest -m live``): the real all-MiniLM-L6-v2 index built with ``python -m src.rag.ingest``. It
  needs the model (downloaded once) but makes no paid call.

Add a case for every two or three new articles.
"""
from __future__ import annotations

import pytest

from src.core.config import get_settings
from src.rag import ingest, retriever
from tests.test_rag import FakeEmbedder

OFFLINE_HIT_RATE = 0.70
LIVE_HIT_RATE = 0.90
LIVE_MRR = 0.70
LIVE_MULTI_RECALL = 0.90

CASES: list[tuple[str, str]] = [
    # Investing Basics
    ("What are the main asset classes I can invest in?", "asset-classes"),
    ("Why do riskier investments usually offer higher returns?", "risk-and-return"),
    ("What's the difference between saving and investing?", "saving-vs-investing"),
    ("How does compound interest make money grow?", "compound-interest"),
    ("How does inflation reduce what my money can buy?", "inflation-and-purchasing-power"),
    ("How can I spot an investment scam like a Ponzi scheme?", "avoiding-investment-fraud"),
    ("What is dollar-cost averaging?", "dollar-cost-averaging"),
    # Stocks
    ("What does it mean to own a share of a company?", "what-is-a-stock"),
    ("Should I use a limit order or a market order?", "order-types"),
    ("What happens to my shares in a 2-for-1 split?", "stock-splits"),
    ("How do companies pay dividends to shareholders?", "dividends"),
    ("What is the difference between common and preferred stock?", "common-vs-preferred-stock"),
    ("What's the difference between growth stocks and value stocks?", "growth-vs-value-stocks"),
    ("What is short selling and buying on margin?", "margin-and-short-selling"),
    ("How does a company go public in an IPO?", "initial-public-offerings"),
    ("What is the difference between small cap and large cap companies?", "market-capitalization"),
    # Bonds
    ("What is a bond?", "what-is-a-bond"),
    ("Why do bond prices go down when interest rates go up?", "interest-rates-and-bond-prices"),
    ("What does a BBB credit rating mean for a bond?", "bond-credit-ratings"),
    ("Are municipal bonds tax-free?", "municipal-bonds"),
    ("How do Series I savings bonds earn interest?", "savings-bonds"),
    ("What's the difference between Treasury bills, notes and bonds?", "treasury-bills-notes-and-bonds"),
    ("How do TIPS protect against inflation?", "tips-inflation-protected-securities"),
    ("What is yield to maturity?", "bond-yields"),
    # ETFs & Mutual Funds
    ("What is an ETF?", "what-is-an-etf"),
    ("What is a mutual fund?", "what-is-a-mutual-fund"),
    ("Should I buy an ETF or a mutual fund?", "etf-vs-mutual-fund"),
    ("What is a fund's expense ratio?", "expense-ratio"),
    ("How does a target date fund change over time?", "target-date-funds"),
    ("What is an index fund?", "index-funds"),
    ("What is a fund's net asset value?", "net-asset-value"),
    ("What are leveraged and inverse ETFs?", "leveraged-and-inverse-etfs"),
    ("What are front-end loads and fund share classes?", "fund-share-classes-and-loads"),
    # Risk & Diversification
    ("Why should I diversify my investments?", "diversification"),
    ("What is volatility?", "volatility"),
    ("What is concentration risk?", "concentration-risk"),
    ("How do I figure out my risk tolerance?", "risk-tolerance"),
    ("What is sequence of returns risk in retirement?", "sequence-of-returns-risk"),
    ("What behavioral biases hurt investors?", "behavioral-biases"),
    # Portfolio Management
    ("What is asset allocation?", "asset-allocation"),
    ("How and when should I rebalance my portfolio?", "rebalancing"),
    ("What does the Sharpe ratio measure?", "sharpe-ratio"),
    ("What does a stock's beta tell me?", "beta-and-capm"),
    ("Is timing the market better than buy and hold?", "market-timing-vs-buy-and-hold"),
    # Market Analysis
    ("What is a bear market?", "bull-and-bear-markets"),
    ("What is the S&P 500 index?", "stock-market-indexes"),
    ("What does a high P/E ratio tell me?", "price-to-earnings-ratio"),
    ("How does the Federal Reserve set interest rates?", "the-federal-reserve-and-interest-rates"),
    ("How do I read a company's balance sheet and income statement?", "reading-financial-statements"),
    # Goal Planning
    ("How big should my emergency fund be?", "building-an-emergency-fund"),
    ("How does a 529 plan help me save for college?", "saving-for-education"),
    ("How much do I need for a down payment on a house?", "saving-for-a-home"),
    # Personal Finance Basics
    ("How does the 50/30/20 budget work?", "50-30-20-budget"),
    ("Is my money protected if my bank or broker fails?", "fdic-and-sipc-protection"),
    ("How is credit card interest charged?", "credit-card-interest"),
    ("Should I pay off debt with the snowball or avalanche method?", "paying-off-debt"),
    ("What goes into my credit score?", "credit-scores-and-reports"),
    # Retirement Accounts
    ("What's the difference between a Roth and a traditional IRA?", "roth-vs-traditional-ira"),
    ("How much can I contribute to an IRA each year?", "ira-contribution-rules"),
    ("What are required minimum distributions?", "required-minimum-distributions"),
    ("How does an HSA work?", "health-savings-accounts"),
    ("How does an employer 401(k) match and vesting work?", "employer-match-and-vesting"),
    ("Can I borrow from my 401(k)?", "401k-loans-and-hardship-withdrawals"),
    ("How do I roll over my old 401(k)?", "rollovers"),
    ("What is a Roth conversion?", "roth-conversions"),
    # Investment Taxes
    ("How are capital gains taxed?", "capital-gains-tax-basics"),
    ("What is the wash sale rule?", "wash-sales"),
    ("What is tax-loss harvesting?", "tax-loss-harvesting"),
    ("How do tax brackets work?", "tax-brackets"),
    # Crypto and options, added with their articles
    ("Should I buy Bitcoin?", "what-is-cryptocurrency"),
    ("How does cryptocurrency work, and is it safe?", "what-is-cryptocurrency"),
    ("What is a covered call option?", "what-are-options"),
    ("What's the difference between a call and a put?", "what-are-options"),
    ("Is options trading too risky for a beginner?", "risks-of-options-trading"),
    ("What is cost basis?", "cost-basis"),
    ("How are qualified dividends taxed?", "how-dividends-are-taxed"),
    # In a beginner's own words, added after the settings were first tuned
    ("What am I actually buying when I buy a stock?", "what-is-a-stock"),
    ("Why did my bond fund lose money when rates rose?", "interest-rates-and-bond-prices"),
    ("Is my cash safe if my bank goes under?", "fdic-and-sipc-protection"),
    ("Can I take money out of my 401k early for an emergency?", "401k-loans-and-hardship-withdrawals"),
    ("What happens to unused money in a health savings account?", "health-savings-accounts"),
    ("Does selling at a loss lower my taxes?", "tax-loss-harvesting"),
    ("Why shouldn't I put everything in one stock?", "concentration-risk"),
    ("How often should I put my portfolio back to its target mix?", "rebalancing"),
    ("What do the letters like AAA mean on a bond?", "bond-credit-ratings"),
    ("Why do people panic sell when prices fall?", "behavioral-biases"),
]

# Questions that need two articles.
MULTI_CASES: list[tuple[str, tuple[str, ...]]] = [
    ("Do index funds cost less than actively managed funds?", ("active-vs-passive-investing", "index-funds")),
    ("What's the difference between an ETF and a mutual fund, and what do they charge?",
     ("etf-vs-mutual-fund", "expense-ratio")),
    ("Should I use a 401(k) or an IRA, and how much can I put in an IRA?", ("401k-vs-ira", "ira-contribution-rules")),
    ("How do I rebalance to keep my asset allocation?", ("rebalancing", "asset-allocation")),
    ("Do TIPS or I bonds protect better against inflation?", ("tips-inflation-protected-securities", "savings-bonds")),
    # Added after the settings were first tuned
    ("What's the difference between a stock and a bond?", ("what-is-a-stock", "what-is-a-bond")),
    ("How do a Roth IRA and an HSA differ?", ("roth-vs-traditional-ira", "health-savings-accounts")),
    ("What is an emergency fund and how does a 50/30/20 budget work?", ("building-an-emergency-fund", "50-30-20-budget")),
    ("How are dividends taxed, and what is the wash sale rule?", ("how-dividends-are-taxed", "wash-sales")),
    ("What's the difference between volatility and beta?", ("volatility", "beta-and-capm")),
    ("Should I pay off credit card debt first or build an emergency fund?", ("paying-off-debt", "building-an-emergency-fund")),
    ("What do the P/E ratio and market cap tell me about a company?", ("price-to-earnings-ratio", "market-capitalization")),
    ("How does a 529 plan compare with saving in an HSA?", ("saving-for-education", "health-savings-accounts")),
    ("What is dollar-cost averaging, and is it better than timing the market?",
     ("dollar-cost-averaging", "market-timing-vs-buy-and-hold")),
    ("What's the difference between a target date fund and an index fund?", ("target-date-funds", "index-funds")),
]


def evaluate(r: retriever.Retriever, k: int | None = None) -> dict:
    """Hit rate, MRR and distinct articles over ``CASES``, and recall over ``MULTI_CASES``."""
    k = k or get_settings().top_k
    misses, reciprocal, distinct, glossary = [], [], [], []
    for question, expected in CASES:
        results = r.search(question, k=k)
        ids = [res["article_id"] for res in results if res.get("kind") != "glossary"]
        glossary.append(len(results) - len(ids))
        distinct.append(len(set(ids)))
        reciprocal.append(1 / (ids.index(expected) + 1) if expected in ids else 0.0)
        if expected not in ids:
            misses.append(f"{question!r}: expected {expected}, got {ids}")
    recalls, partial = [], []
    for question, wanted in MULTI_CASES:
        ids = {res["article_id"] for res in r.search(question, k=k)}
        found = [w for w in wanted if w in ids]
        recalls.append(len(found) / len(wanted))
        if len(found) < len(wanted):
            partial.append(f"{question!r}: missing {sorted(set(wanted) - set(found))}")
    return {
        "hit_rate": 1 - len(misses) / len(CASES),
        "mrr": sum(reciprocal) / len(CASES),
        "distinct_articles": sum(distinct) / len(CASES),
        "glossary_terms": sum(glossary) / len(CASES),
        "multi_recall": sum(recalls) / len(MULTI_CASES),
        "misses": misses,
        "partial": partial,
    }


def report(label: str, m: dict, k: int) -> str:
    return (f"{label} retrieval: hit@{k} {m['hit_rate']:.0%} ({len(CASES) - len(m['misses'])}/{len(CASES)}), "
            f"MRR {m['mrr']:.2f}, {m['distinct_articles']:.1f} articles and {m['glossary_terms']:.1f} glossary terms "
            f"per search, "
            f"multi-article recall {m['multi_recall']:.0%}")


def test_every_case_names_a_real_article():
    ids = {a.id for a in ingest.load_knowledge_base(get_settings())}
    assert not [e for _, e in CASES if e not in ids]
    assert not [w for _, wanted in MULTI_CASES for w in wanted if w not in ids]
    assert len(CASES) >= len(ids) // 3   # one case for every two or three articles


def test_retrieval_eval_offline(kb_index):
    s = get_settings()
    m = evaluate(retriever.Retriever(s, FakeEmbedder(), index_dir=kb_index))
    print(report("offline", m, s.top_k))
    assert m["hit_rate"] >= OFFLINE_HIT_RATE, "\n".join(m["misses"])
    assert 0 < m["mrr"] <= m["hit_rate"] and m["distinct_articles"] >= 1


@pytest.mark.live
def test_retrieval_eval_live():
    s = get_settings()
    retriever.reset()
    m = evaluate(retriever.get_retriever())
    print(report("live", m, s.top_k))
    assert m["hit_rate"] >= LIVE_HIT_RATE, "\n".join(m["misses"])
    assert m["mrr"] >= LIVE_MRR
    assert m["multi_recall"] >= LIVE_MULTI_RECALL, "\n".join(m["partial"])
