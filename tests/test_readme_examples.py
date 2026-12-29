"""docs/api-reference.md and the README stay true: every Python example in it runs offline as written, and every
function it documents exists with a docstring ("Done when")."""
from __future__ import annotations

import importlib
import re

import pytest

from src.core.config import REPO_ROOT

README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
API = (REPO_ROOT / "docs" / "api-reference.md").read_text(encoding="utf-8")
EXAMPLES = re.findall(r"```python\n(.*?)```", API, flags=re.S)

# Every function the reference documents, by module. A new entry there belongs here too.
DOCUMENTED = {
    "src.workflow.workflow": ["build_graph", "run_turn", "resume_turn", "run_button"],
    "src.utils.calculators": ["future_value", "required_monthly_contribution", "projection_series", "months_to_reach",
                              "todays_money", "cagr", "allocation", "weighted_expense_ratio", "diversification_score",
                              "risk_profile", "sector_concentration", "concentration_flags", "volatility",
                              "sharpe_ratio", "portfolio_metrics"],
    "src.data.market_api": ["get_quote", "get_history", "get_fundamentals"],
    "src.data.news_api": ["search_news"],
    "src.rag.retriever": ["search", "to_citation"],
    "src.mcp_server.server": ["search_knowledge_base", "get_article", "get_glossary_term", "list_categories",
                              "get_quote", "analyze_portfolio"],
}


def test_the_api_reference_has_an_example_for_each_part():
    assert len(EXAMPLES) == 5   # conversation, calculators, market and news, search, MCP


@pytest.mark.parametrize("code", EXAMPLES, ids=[f"example_{i + 1}" for i in range(len(EXAMPLES))])
def test_each_example_runs_offline_as_written(code, capsys):
    exec(compile(code, "api-reference", "exec"), {"__name__": "readme_example"})
    assert capsys.readouterr().out.strip()   # each example prints something


def test_the_calculator_example_prints_what_its_comments_say(capsys):
    code = next(c for c in EXAMPLES if "required_monthly_contribution" in c)
    exec(compile(code, "api-reference", "exec"), {"__name__": "readme_example"})
    printed = capsys.readouterr().out.splitlines()
    expected = [m.group(1).strip() for m in re.finditer(r"#\s*(.+)$", code, flags=re.M)]
    assert printed == expected


@pytest.mark.parametrize("module,name", [(m, n) for m, names in DOCUMENTED.items() for n in names])
def test_every_documented_function_exists_with_a_docstring_and_is_in_the_reference(module, name):
    function = getattr(importlib.import_module(module), name)
    assert (function.__doc__ or "").strip(), f"{module}.{name} has no docstring"
    assert f"`{name}" in API, f"{name} isn't in docs/api-reference.md"


README_EXAMPLES = re.findall(r"```python\n(.*?)```", README, flags=re.S)


def test_the_readme_example_runs_offline_as_written(capsys):
    assert len(README_EXAMPLES) == 1
    exec(compile(README_EXAMPLES[0], "README", "exec"), {"__name__": "readme_example"})
    assert capsys.readouterr().out.strip()


def test_the_readme_layout_names_every_source_folder_and_only_real_paths():
    tree = README[README.index("### Project layout"):README.index("## Technology choices")]
    packages = {p.name for p in (REPO_ROOT / "src").iterdir() if (p / "__init__.py").is_file()}
    assert set(re.findall(r"│   [├└]── (\w+)/", tree)) == packages
    for name in re.findall(r"^[├└]── ([\w.\-]+)", tree, flags=re.M):
        assert (REPO_ROOT / name).exists(), f"README layout names {name}, which isn't there"
