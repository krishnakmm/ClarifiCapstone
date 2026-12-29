"""Save a first set of LLM answers for ``saved`` and ``offline`` mode: ``src/data/saved_responses/``.

Walks the real app, without a browser, using the sample profile ("Alex") and the Balanced sample
portfolio: it asks ``QUESTIONS`` in Chat and presses each button that runs an agent. Prices and news come from
the offline files, so the same click in the app builds the same prompt and finds the saved answer.

Run from the repo root, when the prompts have changed. **It calls the LLM** for prompts with no saved answer,
about 15 short calls from empty:

    python -m src.data.build_saved_answers

Files for prompts that no longer exist are deleted. The sample profile is the only one used, because these files are committed.
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

from src.core import saved_answers
from src.core.config import REPO_ROOT, get_settings

PORTFOLIO = "balanced"
QUESTIONS = (
    "What is AAPL trading at?",
    "Tell me about Apple",
    "What about Microsoft?",
    "Should I buy TSLA?",
    "Should I buy Tesla?",
    "Any market news today?",
    "Any NVDA news?",
    "I want to buy a house",
    "$400,000, in 6 years",
    "I want $50,000 in 5 years",
    "How diversified is my portfolio?",
)


def walk(problems: list[str]) -> None:
    """Ask every question and press every agent button, noting anything the app got wrong."""
    from streamlit.testing.v1 import AppTest   # slow to import, and only needed here

    from src.web_app.profile_tab import SAMPLE_PROFILE

    at = AppTest.from_file(str(REPO_ROOT / "src" / "web_app" / "app.py"), default_timeout=120)
    at.session_state["profile"], at.session_state["profile_saved"] = copy.deepcopy(SAMPLE_PROFILE), True
    at.run()

    def check(step: str) -> None:
        if at.exception:
            problems.append(f"{step}: {at.exception[0].value}")

    next(s for s in at.selectbox if s.key == "portfolio_sample").set_value(PORTFOLIO).run()
    check("load the sample portfolio")
    for key in ("portfolio_explain", "portfolio_market_update", "goals_analyze", "markets_news_button"):
        at.button(key=key).click().run()
        check(key)
    for question in QUESTIONS:
        at.chat_input[0].set_value(question).run()
        check(question)


def main() -> int:
    os.environ["RUN_MODE"] = "saved"
    get_settings.cache_clear()
    if not get_settings().openai_api_key:
        print("OPENAI_API_KEY isn't set, so no new answer can be saved.", file=sys.stderr)
        return 1
    folder = saved_answers.COMMITTED_DIR
    used: set[str] = set()

    class Recorder(saved_answers.SavedAnswers):
        """Reads and writes only the committed folder, and remembers which files this walk used."""

        def __init__(self, model, temperature, *, may_call):
            super().__init__(model, temperature, may_call=may_call, read_from=(folder,), save_to=folder)

        def _file_name(self, prompt, llm_string):
            name = super()._file_name(prompt, llm_string)
            used.add(name)
            return name

    before = {p.name for p in folder.glob("*.json")}
    original, saved_answers.SavedAnswers = saved_answers.SavedAnswers, Recorder
    problems: list[str] = []
    try:
        walk(problems)
    finally:
        saved_answers.SavedAnswers = original
    after = {p.name for p in folder.glob("*.json")}
    if problems:
        print("Nothing deleted, because some steps failed:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    for name in after - used:
        Path(folder / name).unlink()
    print(f"{len(used)} prompts: {len(after - before)} new LLM calls, {len(before & used)} already saved, "
          f"{len(after - used)} old files deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
