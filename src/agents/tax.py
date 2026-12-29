"""Tax Education specialist agent.

Explains tax-advantaged accounts and investment taxes from the curated Tax Education articles, through the
same retrieval and citation steps as Finance Q&A (``KnowledgeAgent`` in ``src/agents/finance_qa.py``).
Each source given to the LLM carries its article's tax year, and the LLM is told to name the tax year of any
limit, threshold or rate it states, and to leave out a figure whose source gives none. "How much will I owe?"
and "Which account should I choose?" get the factors and a pointer to IRS.gov or a professional, never a
calculation or a choice; nothing found gets the same pointer instead of a figure.
"""
from __future__ import annotations

from src.agents.finance_qa import FINANCE_QA_INSTRUCTIONS, TAX_NOT_FOUND, TAX_YEAR_RULE, KnowledgeAgent
from src.core.disclaimers import TAX_DISCLAIMER


class TaxAgent(KnowledgeAgent):
    """Explains tax-advantaged accounts and capital-gains basics from the knowledge base, with citations."""

    name = "tax_qa"
    disclaimer = TAX_DISCLAIMER
    topic = "Tax Education"
    instructions = FINANCE_QA_INSTRUCTIONS + TAX_YEAR_RULE
    not_found = TAX_NOT_FOUND
