"""ClariFi — Streamlit Web Interface."""
from __future__ import annotations

import contextvars
import math
import queue
import re
import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Allow both `python -m streamlit run src/web_app/app.py` and plain `streamlit run`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.core import config_report  # noqa: E402
from src.core.config import get_settings, startup_summary  # noqa: E402
from src.core.disclaimers import GENERAL_DISCLAIMER, MARKET_DISCLAIMER  # noqa: E402
from src.core.logger import log_event  # noqa: E402
from src.core.state import RiskTolerance, TurnResult, default_profile  # noqa: E402
from src.data import market_api  # noqa: E402
from src.agents.goals import build_goal_plan, what_if_difference  # noqa: E402
from src.agents.market import (  # noqa: E402
    FUNDAMENTAL_EXPLANATIONS, FUNDAMENTAL_LABELS, MARKETS_TAB_FUNDS, NOT_AVAILABLE, fundamental_values, history_label, holdings_facts,
    range_position, source_label)
from src.agents import portfolio as pf  # noqa: E402
from src.utils.calculators import SECTOR_EQUITY_CLASSES, allocation, goal_simulation, holding_trend, moving_average, price_trend, projection_series, rebased_comparison, required_monthly_contribution, todays_money  # noqa: E402
from src.web_app import admin, keys_panel, knowledge  # noqa: E402
from src.web_app import illustrations as art  # noqa: E402
from src.web_app import profile_tab as profile_ui  # noqa: E402
from src.web_app.components import (  # noqa: E402
    CHAT_INPUT_KEY,
    CHAT_TAB,
    GOALS_TAB,
    KNOWLEDGE_TAB,
    MARKETS_TAB,
    TABS_KEY,
    CHART_PALETTE,
    format_local_time,
    inject_brand_styles,
    metric_row,
    render_answer,
    render_ask_in_chat,
    render_brand_header,
    render_citations,
    render_disclaimer,
    render_tab_note,
    render_freshness_badge,
    render_sidebar_brand,
    user_timezone,
)
from src.workflow.workflow import build_graph, resume_turn, run_button, run_turn  # noqa: E402
from src.workflow import synthesizer  # noqa: E402
from src.core.base_agent import profile_name  # noqa: E402

EXAMPLE_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("What is an ETF?", "Finance Q&A"),
    ("How diversified is my portfolio?", "Portfolio"),
    ("What is AAPL trading at?", "Markets"),
    ("I want $50,000 in 5 years", "Goals"),
    ("Any market news today?", "News"),
    ("Roth IRA vs. Traditional IRA?", "Tax"),
)

# One icon per example topic, shown on its chip.
EXAMPLE_ICONS: dict[str, str] = {
    "Finance Q&A": ":material/school:",
    "Portfolio": ":material/pie_chart:",
    "Markets": ":material/trending_up:",
    "Goals": ":material/flag:",
    "News": ":material/newspaper:",
    "Tax": ":material/receipt_long:",
}

# More example questions, by topic, behind the "More questions" chip: room for many without more chips on screen.
MORE_QUESTIONS: dict[str, tuple[str, ...]] = {
    "Finance Q&A": (
        "What is an index fund?",
        "Stocks vs. bonds: what's the difference?",
        "What does diversification mean?",
        "What is dollar cost averaging?",
        "What is a mutual fund?",
        "How does compound interest work?",
    ),
    "Portfolio": (
        "Is my portfolio too risky for me?",
        "What is the biggest holding in my portfolio?",
        "Are the fund fees in my portfolio high?",
        "How much of my portfolio is in bonds?",
    ),
    "Markets": (
        "How is the market doing today?",
        "Compare AAPL, MSFT and SPY",
        "What is VOO's price?",
        "What is Tesla's P/E ratio?",
    ),
    "Goals": (
        "How much should I save each month to retire at 65?",
        "I want $20,000 for a car in 3 years",
        "What if I only save $300 a month?",
        "How long until I reach $100,000 saving $500 a month?",
    ),
    "News": (
        "Any news about my holdings?",
        "What's the latest news on Apple?",
        "Any news on interest rates?",
        "Any news about the S&P 500 this week?",
    ),
    "Tax": (
        "What is a 401(k)?",
        "How are capital gains taxed?",
        "What is an HSA?",
        "What is tax-loss harvesting?",
    ),
}

@st.cache_resource(show_spinner=False)
def write_config_report_once() -> str | None:
    """Write the configuration report once per app process (``config_report.on_startup``).

    A write failure, such as a read-only file system in a container, only logs a warning.
    """
    if not get_settings().config_report_on_startup:
        return None
    try:
        path, report = config_report.write_report(trigger="app startup")
    except OSError as exc:
        log_event("config_report_failed", level="WARNING", error=type(exc).__name__)
        return None
    log_event("config_report_written", path=str(path), warnings=len(report.warnings))
    return str(path)


@st.cache_resource(show_spinner=False)
def log_startup_once() -> None:
    """One line per app process saying what it runs with: modes, data sources, live agents. Never a key."""
    log_event("app_started", **startup_summary(get_settings()))


@st.cache_resource
def get_compiled_graph():
    """Keep the compiled LangGraph StateGraph + InMemorySaver alive across Streamlit reruns."""
    return build_graph()


def _init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = uuid.uuid4().hex
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "profile" not in st.session_state:
        st.session_state.profile = default_profile()
    if "loaded_portfolio" not in st.session_state:
        st.session_state.loaded_portfolio = None   # nothing until the user loads one
    if "market_lookup_symbol" not in st.session_state:
        st.session_state.market_lookup_symbol = "AAPL"


PROFILE_TAB, PORTFOLIO_TAB = ":material/person: Profile", ":material/pie_chart: Portfolio"
# By tab, the inputs whose value is set through session state (from the profile, or by a button), not by a default.
SEEDED_INPUTS = {
    PROFILE_TAB: ("profile_name_input", "profile_level_input", "profile_risk_input"),
    GOALS_TAB: ("goals_profile_pick", "goals_risk", "goals_target", "goals_years", "goals_savings", "goals_return_pct"),
    PORTFOLIO_TAB: ("portfolio_mode", "portfolio_sample"),
}


def _resend_seeded_inputs() -> None:
    """Streamlit sends a value set through session state to the browser only in the run that sets it. A click while
    the page is still loading makes the browser drop that run: it then shows the input's own default (a slider's
    minimum) and sends it back as the user's choice. So the values are set again in every run, except while the user
    stays on the input's tab, where that could undo a slider they're still moving, unless the last run was cut off."""
    previous = st.session_state.get("last_tab")
    current = st.session_state.get(TABS_KEY) or PROFILE_TAB
    cut_off = not st.session_state.get("run_finished", True)
    for tab, keys in SEEDED_INPUTS.items():
        if cut_off or not previous == current == tab:
            for key in keys:
                if key in st.session_state:
                    st.session_state[key] = st.session_state[key]
    st.session_state.run_finished = False   # main() sets it to True at the end


def _reset_conversation() -> None:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.chat_history = []
    for key in ("goal_offer", "goal_saved_note", "goal_offers_declined", "permission", CHAT_JOB, CHAT_QUEUE):
        st.session_state.pop(key, None)


RUN_MODE_NOTES = {   # live mode shows nothing
    "saved": "**Saved data mode.** Prices and news are saved copies. Each AI answer is paid for once, then reused.",
    "offline": "**Offline mode.** Prices, news and AI answers are saved copies. Nothing is called.",
}


def _render_sidebar() -> None:
    with st.sidebar:
        render_sidebar_brand()
        note = RUN_MODE_NOTES.get(get_settings().run_mode)
        if note:
            st.info(note, icon=":material/cloud_off:")

        if profile_ui.is_saved() and st.button(
            "New conversation",
            icon=":material/add_comment:",
            width="stretch",
            type="primary",
            help="Clears the chat only. To start over completely, use Reset profile below.",
        ):
            _reset_conversation()

        st.divider()
        profile_ui.render_sidebar_summary()

        st.divider()
        st.caption(
            "**Six specialist coaches:** Finance Q&A · Portfolio Analysis · Market Analysis · "
            "Goal Planning · News Synthesizer · Tax Education"
        )

        st.space("small")
        keys_panel.render_keys_panel(get_settings())
        admin.render_admin_box(get_settings())


def _press(button: str, query: str, **options: Any) -> dict[str, dict[str, Any]]:
    """Run the specialists behind a button through the orchestrator: {agent name: its result}. The UI never
    calls an agent itself."""
    turn = run_button(get_compiled_graph(), button, st.session_state.thread_id, query=query,
                      profile=st.session_state.profile, **options)
    return _take(turn, button)


def _take(turn: TurnResult, button: str) -> dict[str, dict[str, Any]]:
    """The results by agent, or {} while the app waits for permission to send the user's own holdings."""
    if turn.get("approval"):
        st.session_state.permission = {"for": button, "question": turn["answer"]}
    else:
        st.session_state.pop("permission", None)
    return {r["agent"]: r for r in turn["results"]}


def _ask_permission(where: str) -> dict[str, dict[str, Any]] | None:
    """Show the question waiting for this button or for Chat. After a click: the results by agent."""
    waiting = st.session_state.get("permission")
    if not waiting or waiting["for"] != where:
        return None
    with st.container(border=True):
        st.markdown(waiting["question"])
        with st.container(horizontal=True, gap="small"):
            yes = st.button("Yes, continue", type="primary", key=f"permission_yes_{where}")
            no = st.button("No, keep it local", key=f"permission_no_{where}")
    if not (yes or no):
        return None
    call = {"graph": get_compiled_graph(), "allowed": yes, "thread_id": st.session_state.thread_id,
            "profile": st.session_state.profile}
    if where == "chat":
        _start_chat_job(resume_turn, **call)
        st.session_state.pop("permission", None)   # answered
        _answer_waiting()
        return {}
    return _take(resume_turn(**call), where)


# What Chat shows while an answer is made: one line per graph node as it starts; nodes not listed keep
# the line as it is.
PROGRESS_START = "Reading your question..."
PROGRESS_STEPS = {
    "route": "Choosing a specialist...",
    "finance_qa": "Searching the knowledge base...",
    "tax_qa": "Searching the tax articles...",
    "portfolio": "Looking at the portfolio...",
    "market": "Looking up market data...",
    "goals": "Working out the numbers...",
    "news": "Finding recent news...",
    "synthesizer": "Checking the answer...",
}
PROGRESS_POLL_SECONDS = 0.1


class DraftView:
    """A specialist's answer while it's written, from the pieces ``run_turn`` passes ``on_draft``. One answer
    at a time: the same specialist trying again starts over, and a second specialist ends the draft, since the
    final answer will combine them. ``shown`` is only what the output guard's check lets through."""

    def __init__(self, name: str = "") -> None:
        self.name, self.agent, self.run, self.text, self.several = name, "", "", "", False

    def add(self, agent: str, run: str, piece: str) -> None:
        if self.several:
            return
        if not self.run:
            self.agent, self.run = agent, run
        elif run != self.run:
            if agent != self.agent:
                self.several, self.text = True, ""
                return
            self.run, self.text = run, ""
        self.text += piece

    def shown(self) -> str:
        return "" if self.several else synthesizer.preview(self.text, self.name)


# Streamlit stops the script and starts it again on any click or message, also while an answer is being made. So the
# answer being made (the job) and the questions waiting for it (the queue) live in the session, and the next run carries on.
CHAT_JOB, CHAT_QUEUE = "chat_job", "chat_queue"


@dataclass
class ChatJob:
    """One call to ``run_turn`` or ``resume_turn`` in a worker thread, and what it has reported so far."""

    future: Future[TurnResult]
    steps: queue.SimpleQueue[str]
    pieces: queue.SimpleQueue[tuple[str, str, str]]
    view: DraftView
    asked: dict[str, str] | None = None   # the question and its time; None when it carries on after a permission
    label: str = PROGRESS_START
    in_history: bool = False


def _start_chat_job(call: Any, /, *, asked: dict[str, str] | None = None, **kwargs: Any) -> None:
    """Start the call. The worker gets a copy of this run's context, so per-turn settings travel with it; it never
    touches Streamlit."""
    steps: queue.SimpleQueue[str] = queue.SimpleQueue()
    pieces: queue.SimpleQueue[tuple[str, str, str]] = queue.SimpleQueue()
    job = ChatJob(Future(), steps, pieces, DraftView(profile_name(kwargs.get("profile"))), asked)
    st.session_state[CHAT_JOB] = job   # Streamlit can stop the run here, so the call starts only once the job is kept
    pool = ThreadPoolExecutor(max_workers=1)
    job.future = pool.submit(contextvars.copy_context().run, call, on_progress=steps.put,
                             on_draft=lambda *piece: pieces.put(piece), **kwargs)
    pool.shutdown(wait=False)   # the thread ends with the call


def _follow_chat_job(job: ChatJob) -> None:
    """Show a status line that follows the graph's steps, and the answer as it's written, until the job is done."""
    slot, drawn = st.empty(), ""
    with slot.container():
        status = st.status(job.label, expanded=False)
        if waiting := len(st.session_state.get(CHAT_QUEUE, [])):
            st.caption(f":material/schedule: {waiting} more question{'' if waiting == 1 else 's'} waiting. "
                       "ClariFi answers them in order.")
        body = st.empty()
    while True:
        done = job.future.done()   # read first, so the last pieces are still shown
        while not job.steps.empty():
            if label := PROGRESS_STEPS.get(job.steps.get()):
                job.label = label
                status.update(label=label)
        while not job.pieces.empty():
            job.view.add(*job.pieces.get())
        if (text := job.view.shown()) != drawn:
            drawn = text
            with body.container():
                if text:
                    with st.chat_message("assistant"):
                        st.markdown(text + " ▌")
        if done:
            break
        time.sleep(PROGRESS_POLL_SECONDS)
    slot.empty()


def _keep_chat_answer(job: ChatJob) -> None:
    """Put a finished job in the chat. Streamlit can stop the run at any use of the session, so the job is dropped
    last and each step can safely run twice."""
    try:
        turn = job.future.result()
    except Exception:
        st.session_state.pop(CHAT_JOB, None)   # or every later run would fail on it too
        raise
    entries = [{"role": "user", "content": turn.get("question", job.asked["content"]), "at": job.asked["at"]}] if job.asked else []
    if not turn.get("approval"):   # otherwise the Chat tab shows the question, with Yes and No
        entries.append({"role": "assistant", "turn": turn, "at": _utc_now()})
    history = st.session_state.chat_history
    if not job.in_history:
        history.extend(entries)
        job.in_history = True
    _take(turn, "chat")
    if job.asked and not turn.get("approval"):
        _offer_profile_change(turn)
        _offer_goal(turn)
    st.session_state.pop(CHAT_JOB, None)


def _chat_asks_permission() -> bool:
    return (st.session_state.get("permission") or {}).get("for") == "chat"


def _answer_waiting() -> None:
    """Finish the answer being made, then answer each waiting question in turn. It stops at one that needs the user's
    permission; the rest wait for the reply."""
    while True:
        job = st.session_state.get(CHAT_JOB)
        waiting = st.session_state.setdefault(CHAT_QUEUE, [])
        if job is None:
            if not waiting:
                return
            asked = waiting[0]
            _start_chat_job(run_turn, asked=asked, graph=get_compiled_graph(), query=asked["content"],
                            thread_id=st.session_state.thread_id, portfolio=st.session_state.get("loaded_portfolio"),
                            profile=st.session_state.profile)   # only a portfolio the user loaded
            continue
        if waiting and waiting[0] is job.asked:
            del waiting[0]
        _follow_chat_job(job)
        _keep_chat_answer(job)
        if _chat_asks_permission():
            return


def _submit_query(query: str) -> None:
    """Answer a chat message, after any still waiting."""
    st.session_state.setdefault(CHAT_QUEUE, []).append({"content": query, "at": _utc_now()})
    _answer_waiting()


def _offer_profile_change(turn: TurnResult) -> None:
    """A risk tolerance stated in chat ("I'm fairly cautious") is offered, not applied: the Chat tab
    asks before the profile changes."""
    update = next((r["data"]["profile_update"] for r in turn.get("results", [])
                   if (r.get("data") or {}).get("profile_update")), None)
    if update and update.get("risk_tolerance") != (st.session_state.profile or {}).get("risk_tolerance"):
        st.session_state.profile_change_offer = {"risk_tolerance": update["risk_tolerance"]}


def _accept_profile_change() -> None:
    offer = st.session_state.pop("profile_change_offer", None)
    if not offer:
        return
    st.session_state.profile = {**(st.session_state.profile or default_profile()),
                                "risk_tolerance": offer["risk_tolerance"], "source": "chat"}
    for key in profile_ui.GOALS_TAB_KEYS:   # the Goals tab follows the new risk tolerance
        st.session_state.pop(key, None)
    st.session_state.pop("profile_inputs_seeded", None)   # the Profile tab's form shows it too
    log_event("profile_changed_from_chat", risk_tolerance=offer["risk_tolerance"])


def _render_profile_change_offer() -> None:
    offer = st.session_state.get("profile_change_offer")
    if not offer:
        return
    current = (st.session_state.profile or {}).get("risk_tolerance") or "not set"
    with st.container(border=True):
        st.markdown(f":material/manage_accounts: You mentioned a **{offer['risk_tolerance']}** risk tolerance. "
                    f"Update your profile from **{current}** to **{offer['risk_tolerance']}**?")
        yes, no = st.columns(2)
        with yes:
            st.button("Yes, update my profile", type="primary", key="profile_offer_yes",
                      on_click=_accept_profile_change, width="stretch")
        with no:
            st.button("No, keep it", key="profile_offer_no", width="stretch",
                      on_click=lambda: st.session_state.pop("profile_change_offer", None))


def _goal_text(goal: dict[str, Any]) -> str:
    """"House", $40,000 in 6 years, as Markdown."""
    return rf"**{_md_escape(goal['name'])}**, \${goal['target']:,.0f} in {_timeline_text(goal['years'])}"


def _timeline_text(years: float) -> str:
    months = round(years * 12)
    if months % 12 and months < 24:
        return f"{months} month{'' if months == 1 else 's'}"
    return f"{round(months / 12, 1):g} year{'' if months == 12 else 's'}"


def _offer_goal(turn: TurnResult) -> None:
    """A goal worked out in chat is offered for the profile, never saved without a yes."""
    st.session_state.pop("goal_saved_note", None)
    results = [r for r in turn.get("results", []) if r.get("agent") == "goals"]
    if not results:
        return   # about something else: an open offer stays
    st.session_state.pop("goal_offer", None)
    goal = (results[0].get("data") or {}).get("goal_offer")
    if not goal or not profile_ui.is_saved():
        return
    action = profile_ui.goal_offer_action(st.session_state.profile, goal, get_settings())
    if action is None:
        # Already in the profile: what the user has saved still goes on the Goals tab's slider.
        if goal["current_savings"] and st.session_state.get("goals_profile_pick", "").casefold() == goal["name"].casefold():
            _set_goal_savings(goal)
        return
    if _goal_key(goal) not in st.session_state.get("goal_offers_declined", []):
        st.session_state.goal_offer = {**goal, "action": action}


def _goal_key(goal: dict[str, Any]) -> tuple[str, float, float]:
    return goal["name"].casefold(), goal["target"], goal["years"]


def _set_goal_savings(goal: dict[str, Any]) -> None:
    st.session_state.goals_savings = int(min(max(round(goal["current_savings"]), 0), GOAL_SAVINGS_MAX))


def _accept_goal() -> None:
    """Save the offered goal, and have the Goals tab open on it with the amounts from the chat."""
    goal = st.session_state.pop("goal_offer", None)
    if not goal:
        return
    try:
        profile = profile_ui.with_goal(st.session_state.profile, goal, get_settings())
    except profile_ui.ProfileError as err:
        st.session_state.goal_saved_note = {"error": " ".join(err.problems)}
        return
    st.session_state.profile = profile
    for key in (*profile_ui.GOALS_TAB_KEYS, "profile_inputs_seeded", "profile_goals_frame"):
        st.session_state.pop(key, None)   # both tabs start again from the new profile
    st.session_state.goals_profile_pick = next(
        g["name"] for g in profile["goals"] if g["name"].casefold() == goal["name"].casefold())
    _use_profile_goal()
    _set_goal_savings(goal)
    if goal.get("annual_return") is not None:   # only a return the user stated
        st.session_state.goals_return_pct = round(goal["annual_return"] * 100, 2)
    st.session_state.goal_saved_note = {"goal": goal}
    log_event("goal_saved_from_chat", action=goal["action"], goals=len(profile["goals"]))   # never its name or amounts


def _decline_goal() -> None:
    goal = st.session_state.pop("goal_offer", None)
    if goal:
        st.session_state.goal_offers_declined = [*st.session_state.get("goal_offers_declined", []), _goal_key(goal)]


def _render_goal_offer() -> None:
    note = st.session_state.get("goal_saved_note")
    if note and note.get("error"):
        st.warning(f"That goal couldn't be saved. {note['error']}", icon=":material/warning:")
    elif note:
        with st.container(border=True):
            render_tab_note(f"Saved {_goal_text(note['goal'])}. Adjust it, or have it explained, on the",
                            ":material/check_circle:", "Goals tab", GOALS_TAB, key="saved_goal")
    goal = st.session_state.get("goal_offer")
    if not goal:
        return
    with st.container(border=True):
        if goal["action"] == "full":
            st.markdown(f":material/flag: Your profile already has {get_settings().profile_max_goals} goals, the most it "
                        f"holds. To keep {_goal_text(goal)}, first remove one on the **Profile** tab.")
            st.button("OK", key="goal_offer_no", on_click=_decline_goal)
            return
        question = (f"Save {_goal_text(goal)}, to your profile?" if goal["action"] == "add"
                    else f"Your profile already has a goal with this name. Change it to {_goal_text(goal)}?")
        st.markdown(f":material/flag: {question}")
        yes, no = st.columns(2)
        with yes:
            st.button("Yes, save it" if goal["action"] == "add" else "Yes, change it", type="primary",
                      key="goal_offer_yes", on_click=_accept_goal, width="stretch")
        with no:
            st.button("No, thanks", key="goal_offer_no", on_click=_decline_goal, width="stretch")


def _utc_now() -> str:
    """Now, as a UTC ISO timestamp (shown in the user's time zone when rendered)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def chat_exchanges(history: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Chat history (stored oldest first) as exchanges, newest first.

    Each exchange is a question followed by its answer(s), so a question stays above its own answer.
    """
    exchanges: list[list[dict[str, Any]]] = []
    for item in history:
        if item.get("role") == "user" or not exchanges:
            exchanges.append([item])
        else:
            exchanges[-1].append(item)
    return exchanges[::-1]


def _render_message_time(item: dict[str, Any], tz: Any) -> None:
    if item.get("at"):
        st.caption(f":material/schedule: {format_local_time(item['at'], tz)}")


KNOWLEDGE_NOTE = "Prefer to read? Browse articles by topic, with sources and further reading, in the"
MARKETS_CHAT_NOTE = "For questions like \"How is the market doing today?\", ask on the"
GOALS_CHAT_NOTE = "Prefer to describe your goal in your own words? Tell ClariFi on the"
# Questions the "Ask in Chat" links fill in; the user can edit them before sending.
PORTFOLIO_CHAT_QUESTION = "How diversified is my portfolio, and what do its fees mean for me?"
MARKETS_CHAT_QUESTION = "What do {symbol}'s recent price trend and key figures tell me?"


def goal_chat_question(plan: dict[str, Any]) -> str:
    """The goal as a question Chat's Goal Planning can answer on its own: name, amount and time."""
    years = plan["years"]
    span = f"{years:g} year" + ("" if years == 1 else "s")
    goal = f"my {plan['name']} goal" if plan.get("name") else "my goal"
    return f"I want ${plan['target']:,.0f} for {goal} in {span}. What would change how much I need to save?"
GOALS_SCOPE_NOTE = (
    "This planner is for saving toward something by a certain date. You can include money you've already saved. "
    "It doesn't cover loans, such as auto, home or student loans."
)
# Dollar signs are escaped: Streamlit reads $...$ as a formula.
GOALS_CHAT_EXAMPLE = r'For example: "I want \$40,000 for a house in 6 years, and I have \$5,000 saved"'
CHAT_PLACEHOLDER = "Ask a question, like \"What is an ETF?\", or share a goal, like \"I want $40,000 for a house in 6 years\""


def _render_choices() -> None:
    """Reply buttons when ClariFi asked what the user meant, or to swap its best guess for the other choice."""
    last = st.session_state.chat_history[-1] if st.session_state.chat_history else {}
    choices = (last.get("turn") or {}).get("choices") or []
    if not choices:
        return
    with st.container(key="chat_choices", horizontal=True, wrap=True, gap="small"):
        clicked = next((c for c in choices if st.button(c, key=f"choice_{c}", type="primary")), None)
    if clicked:
        _submit_query(clicked)
        st.rerun()


def _render_example_questions() -> bool:
    """The example questions as chips in one wrapping row, styled by the `example_chips` key. True if one was
    clicked; it's already asked."""
    with st.container(key="example_chips", horizontal=True, wrap=True, gap="small"):
        for idx, (question, tag) in enumerate(EXAMPLE_QUESTIONS):
            if st.button(question, key=f"example_q_{idx}", help=f"Topic: {tag}", icon=EXAMPLE_ICONS[tag]):
                _submit_query(question)
                return True
        return _render_more_questions()


def _render_more_questions() -> bool:
    """The last chip: a pop-over with more example questions, one topic at a time. True if one was clicked; it's
    already asked."""
    with st.popover("More questions", icon=":material/expand_more:", help="More example questions, by topic"):
        topic = st.pills("Topic", list(MORE_QUESTIONS), key="more_questions_topic", default="Finance Q&A",
                         format_func=lambda t: f"{EXAMPLE_ICONS[t]} {t}", label_visibility="collapsed")
        topic = topic or "Finance Q&A"   # clicking the chosen topic again clears it; show the first one then
        for idx, question in enumerate(MORE_QUESTIONS[topic]):
            if st.button(question.replace("$", r"\$"), key=f"more_q_{topic}_{idx}", type="tertiary"):
                _submit_query(question)
                return True
    return False


def _render_chat_tab() -> None:
    art.render_tab_header("chat")
    render_tab_note(KNOWLEDGE_NOTE, ":material/menu_book:", "Knowledge tab", KNOWLEDGE_TAB, key="to_knowledge")
    if st.session_state.chat_history and _render_example_questions():   # before the first message: the welcome card
        st.rerun()   # close the pop-over and show the answer

    user_prompt = st.chat_input(CHAT_PLACEHOLDER, key=CHAT_INPUT_KEY)
    if user_prompt is not None:
        _submit_query(user_prompt)
    elif st.session_state.get(CHAT_JOB) or (st.session_state.get(CHAT_QUEUE) and not _chat_asks_permission()):
        _answer_waiting()   # the last run was stopped before it could finish these

    if _ask_permission("chat") is not None:
        st.rerun()
    _render_choices()
    _render_profile_change_offer()
    _render_goal_offer()

    if not st.session_state.chat_history:
        name = (st.session_state.profile or {}).get("name")
        with st.container(border=True, key="chat_welcome"):
            drawing, words = st.columns([1, 5], vertical_alignment="center")
            with drawing:
                st.markdown(art.scene_svg("chat", width=120), unsafe_allow_html=True)
            with words:
                st.markdown(
                    f"**Welcome{', ' + profile_ui.md_escape(name) if name else ''}.** Pick a question below, or type "
                    "your own in the box. ClariFi passes it to the right one of its six specialist coaches."
                )
            asked = _render_example_questions()
            render_disclaimer(GENERAL_DISCLAIMER)
        if asked:
            st.rerun()   # show the answer in place of this card
    else:
        tz = user_timezone()
        st.caption("Your newest question and its answer are at the top, next to the question box. Scroll down for earlier ones.")
        exchanges = chat_exchanges(st.session_state.chat_history)   # newest exchange first
        for number, exchange in zip(range(len(exchanges), 0, -1), exchanges, strict=True):
            for part, item in enumerate(exchange):
                if item["role"] == "user":
                    with st.chat_message("user"):
                        _render_message_time(item, tz)
                        st.markdown(item["content"])
                else:
                    with st.chat_message("assistant"):
                        _render_message_time(item, tz)
                        render_answer(item["turn"], key=f"{number}_{part}")   # the same on every rerun


PORTFOLIO_MODES = ("Sample", "Enter manually", "Upload a file")
SOURCE_LABELS = {
    "sample": "Sample portfolio · illustrative prices, not live quotes",
    "upload": "Uploaded file",
    "manual": "Entered by hand",
}


def _md_escape(text: str) -> str:
    """Text shown as itself in Markdown (a file name can hold *, _ or [)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$])", r"\\\1", text)


def _set_loaded_portfolio(portfolio: dict[str, Any] | None) -> None:
    """The portfolio chat and Goal Planning use (only one the user loaded)."""
    st.session_state.loaded_portfolio = portfolio
    st.session_state.pop("portfolio_errors", None)


def _show_portfolio_errors(err: pf.PortfolioError) -> None:
    st.session_state.portfolio_errors = {"items": [str(p) for p in err.problems], "more": err.more}


def _load_selected_sample() -> None:
    stem = st.session_state.get("portfolio_sample")
    if stem:
        _set_loaded_portfolio(pf.load_sample(stem))


def _load_upload() -> None:
    file = st.session_state.get("portfolio_upload")
    if file is None:
        return
    try:
        _set_loaded_portfolio(pf.parse_portfolio(file.getvalue(), file.name))
    except pf.PortfolioError as err:
        _show_portfolio_errors(err)


def _use_manual_rows(rows: list[dict[str, Any]]) -> None:
    filled = [r for r in rows if any(not pf.is_blank(v) for v in r.values())]
    try:
        holdings = pf.check_holdings(filled, first_row=1, max_rows=get_settings().portfolio_max_rows)
    except pf.PortfolioError as err:
        _show_portfolio_errors(err)
        return
    _set_loaded_portfolio(pf.make_portfolio(holdings, "My portfolio", "manual"))


def _manual_frame(portfolio: dict[str, Any] | None) -> pd.DataFrame:
    rows = [{c: h.get(c) for c in pf.COLUMNS} for h in (portfolio or {}).get("holdings", [])]
    frame = pd.DataFrame(rows, columns=list(pf.COLUMNS))
    for c in ("quantity", "price", "expense_ratio_pct"):
        frame[c] = pd.to_numeric(frame[c])
    return frame


def _start_manual_from_loaded() -> None:
    st.session_state.portfolio_manual_frame = _manual_frame(st.session_state.get("loaded_portfolio"))
    st.session_state.portfolio_editor_version = st.session_state.get("portfolio_editor_version", 0) + 1


def _chart_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=16, l=12, r=12),
        legend=dict(orientation="h", y=-0.1),
    )
    return fig


# Each category keeps its colour whatever its rank, so the same class looks the same in every portfolio.
# No two share a colour, as the asset class and asset type charts sit side by side. Like CHART_PALETTE, each is
# readable on the light and the dark background alike.
PORTFOLIO_COLORS = {
    "us_equity": "#0F766E", "intl_equity": "#6366F1", "bond": "#0369A1", "real_estate": "#DB2777",
    "cash": "#D97706", "other": "#6B7280", "fund": "#C026D3", "stock": "#16A34A",
}
# The sector chart: grey for broad funds, which aren't one sector, and amber only for a flagged sector.
BROAD_FUNDS = "Broad funds (no single sector)"
NEUTRAL_COLOR = "#6B7280"
FLAGGED_COLOR = "#D97706"
MIX_LABEL_MIN_PCT = 7   # a narrower part of a mix bar has no room for its percentage


def _donut(shares: dict[str, float], labels: dict[str, str], title: str) -> go.Figure:
    frame = pd.DataFrame({"part": [labels.get(k, k) for k in shares], "pct": list(shares.values())})
    colors = {labels.get(k, k): PORTFOLIO_COLORS.get(k, "#6B7280") for k in shares}
    fig = px.pie(frame, values="pct", names="part", hole=0.52, color="part", color_discrete_map=colors)
    fig.update_traces(hovertemplate="%{label}: %{value:.1f}%<extra></extra>", sort=False)
    return _chart_layout(fig, title)


def sector_chart_frame(holdings: list[dict[str, Any]]) -> pd.DataFrame:
    """Sector shares of the equity holdings, smallest first, after a row for broad funds."""
    equity = [h for h in holdings if h["asset_class"] in SECTOR_EQUITY_CLASSES]
    total = sum(h["value"] for h in equity)
    if total <= 0:
        return pd.DataFrame(columns=["sector", "pct"])
    shares: dict[str, float] = {}
    for h in equity:
        key = h.get("sector") or BROAD_FUNDS
        shares[key] = shares.get(key, 0.0) + h["value"] / total * 100
    return pd.DataFrame(sorted(shares.items(), key=lambda kv: (kv[0] != BROAD_FUNDS, kv[1])), columns=["sector", "pct"])


def sector_chart(holdings: list[dict[str, Any]], analysis: dict[str, Any]) -> go.Figure | None:
    """Sector shares with the concentration line, or None with no stock holdings. The line skips the broad funds
    bar: a large one isn't a warning."""
    frame = sector_chart_frame(holdings)
    if frame.empty:
        return None
    flagged = analysis["sectors"]["flagged"]
    colors = [NEUTRAL_COLOR if s == BROAD_FUNDS else FLAGGED_COLOR if s in flagged else CHART_PALETTE[0]
              for s in frame["sector"]]
    fig = go.Figure(go.Bar(x=frame["pct"], y=frame["sector"], orientation="h", marker_color=colors,
                           hovertemplate="%{y}: %{x:.1f}% of stock holdings<extra></extra>"))
    first_sector = int(frame["sector"].iloc[0] == BROAD_FUNDS)
    if first_sector < len(frame):
        threshold = analysis["sector_threshold_pct"]
        top = len(frame) - 0.5   # bar n spans n - 0.5 to n + 0.5
        fig.add_shape(type="line", x0=threshold, x1=threshold, y0=first_sector - 0.5, y1=top,
                      line=dict(dash="dash", color=FLAGGED_COLOR))
        fig.add_annotation(x=threshold, y=top, text=f"{threshold:g}% flag", showarrow=False, yanchor="bottom")
    fig.update_layout(xaxis_title="% of stock holdings")
    return _chart_layout(fig, "Sectors (stock holdings)")


def mix_chart(rows: list[dict[str, Any]]) -> go.Figure:
    """``pf.profile_comparison`` as one stacked bar per portfolio, in the asset class donut's colours."""
    keys = {label: key for key, label in pf.ASSET_CLASS_LABELS.items()}
    fig = go.Figure()
    for row in rows:
        mix = {"This portfolio": row["yours"], **{k: v for k, v in row.items() if k not in ("asset_class", "yours")}}
        fig.add_bar(
            x=list(mix.values()), y=list(mix), orientation="h", name=row["asset_class"],
            marker_color=PORTFOLIO_COLORS[keys[row["asset_class"]]],
            text=[f"{pct:.0f}%" if pct >= MIX_LABEL_MIN_PCT else "" for pct in mix.values()],
            textposition="inside", insidetextanchor="middle", textangle=0, textfont_color="white",
            hovertemplate="%{y}: %{x:.1f}% " + row["asset_class"].lower().replace("us ", "US ") + "<extra></extra>",
        )
    fig.update_layout(barmode="stack", bargap=0.35, height=300, legend_traceorder="normal")
    fig.update_xaxes(range=[0, 100], visible=False)   # the parts carry their own percentages
    fig.update_yaxes(autorange="reversed")   # this portfolio on top
    return _chart_layout(fig, "Asset mix")


def _render_portfolio_loaders() -> None:
    mode = st.segmented_control("Load a portfolio", PORTFOLIO_MODES, default=PORTFOLIO_MODES[0], key="portfolio_mode")
    samples = pf.sample_portfolios()
    if mode == "Sample":
        st.selectbox(
            "Choose a sample portfolio",
            options=list(samples),
            format_func=samples.get,
            index=None,
            placeholder="Choose one of the sample portfolios…",
            key="portfolio_sample",
            on_change=_load_selected_sample,
        )
        st.caption(f"{len(samples)} made-up portfolios, each a different mix of stocks, funds and cash. Prices are illustrative.")
    elif mode == "Enter manually":
        st.caption(
            "Add one row per holding. Pick the asset class, type and sector from the lists; leave the sector blank "
            "for broad, bond and cash funds. Expense ratio is in percent (0.03 means 0.03%)."
        )
        if st.session_state.get("loaded_portfolio"):
            st.button("Start from the loaded portfolio", icon=":material/content_copy:", on_click=_start_manual_from_loaded)
        frame = st.session_state.get("portfolio_manual_frame")
        edited = st.data_editor(
            frame if frame is not None else _manual_frame(None),
            key=f"portfolio_editor_{st.session_state.get('portfolio_editor_version', 0)}",
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", max_chars=10),
                "quantity": st.column_config.NumberColumn("Quantity", min_value=0.0, format="%.4g"),
                "price": st.column_config.NumberColumn("Price ($)", min_value=0.0, format="dollar"),
                "asset_class": st.column_config.SelectboxColumn("Asset class", options=list(pf.ASSET_CLASSES)),
                "asset_type": st.column_config.SelectboxColumn("Asset type", options=list(pf.ASSET_TYPES)),
                "sector": st.column_config.SelectboxColumn("Sector", options=list(pf.SECTORS)),
                "name": st.column_config.TextColumn("Name", max_chars=pf.MAX_NAME_CHARS),
                "expense_ratio_pct": st.column_config.NumberColumn("Expense ratio (%)", min_value=0.0, max_value=pf.MAX_EXPENSE_RATIO_PCT, format="%.3f"),
            },
        )
        if st.button("Use this portfolio", type="primary", icon=":material/check:", key="portfolio_use_manual"):
            _use_manual_rows(edited.astype(object).where(edited.notna(), None).to_dict("records"))
            st.rerun()
    else:
        settings = get_settings()
        st.file_uploader(
            "Upload a portfolio (.csv or .json)",
            type=["csv", "json"],
            key="portfolio_upload",
            on_change=_load_upload,
            help=f"Up to {settings.portfolio_max_upload_kb:,} KB and {settings.portfolio_max_rows} holdings. "
                 "Columns: " + ", ".join(pf.COLUMNS) + " (sector, name and expense_ratio_pct are optional).",
        )
        left, right = st.columns(2)
        with left:
            st.download_button(
                "Download a blank template",
                pf.TEMPLATE_CSV,
                file_name="clarifi_portfolio_template.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with right:
            current = st.session_state.get("portfolio_sample")
            stem = st.selectbox(
                "Or download a sample to edit",
                options=list(samples),
                format_func=samples.get,
                index=list(samples).index(current) if current in samples else 0,
                key="portfolio_download_sample",
            )
            st.download_button(
                f"Download {samples[stem]}",
                pf.sample_bytes(stem),
                file_name=f"{stem}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

    errors = st.session_state.get("portfolio_errors")
    if errors:
        more = f"\n- …and {errors['more']} more" if errors["more"] else ""
        st.error("**That portfolio couldn't be loaded:**\n" + "\n".join(f"- {e}" for e in errors["items"]) + more,
                 icon=":material/error:")


def _render_loaded_portfolio(portfolio: dict[str, Any]) -> None:
    """Collapsible sections: metrics (with charts), analysis and risk, open to start with; then the holdings table and
    the market update, closed."""
    holdings = portfolio["holdings"]
    total = sum(h["value"] for h in holdings)
    head, clear = st.columns([4, 1])
    with head:
        st.markdown(f"#### {_md_escape(portfolio['name'])}")
        st.caption(SOURCE_LABELS.get(portfolio.get("source"), ""))
    with clear:
        st.button("Clear", icon=":material/close:", on_click=_set_loaded_portfolio, args=(None,),
                  width="stretch", key="portfolio_clear")
    analysis = pf.analyze_portfolio(portfolio)
    with st.expander("Metrics", expanded=True, icon=":material/pie_chart:"):
        largest = max(holdings, key=lambda h: h["value"])
        with st.container(key="portfolio_tiles"):   # each tile gets an icon from the stylesheet
            metric_row({
                "Total value": f"${total:,.0f}",
                "Holdings": str(len(holdings)),
                "Largest holding": f"{largest['ticker']} · {largest['value'] / total * 100:.0f}%",
            })

        c1, c2, c3 = st.columns(3)
        with c1:
            st.plotly_chart(_donut(allocation(holdings, "asset_class"), pf.ASSET_CLASS_LABELS, "By asset class"),
                            width="stretch")
        with c2:
            st.plotly_chart(_donut(allocation(holdings, "asset_type"), pf.ASSET_TYPE_LABELS, "By asset type"),
                            width="stretch")
        with c3:
            sectors = sector_chart(holdings, analysis)
            if sectors is None:
                st.info("No stock holdings, so there's no sector mix to show.", icon=":material/info:")
            else:
                st.plotly_chart(sectors, width="stretch")

    with st.expander("Analysis", expanded=True, icon=":material/insights:"):
        _render_portfolio_analysis(analysis)
    with st.expander("Risk and comparison", expanded=True, icon=":material/speed:"):
        _render_risk(portfolio)
        _render_profile_comparison(analysis)

    refreshed = "priced_at" in portfolio
    table = pd.DataFrame([
        {
            "Ticker": h["ticker"], "Name": h["name"], "Quantity": h["quantity"], "Price ($)": h["price"],
            **({"Price from": price_source_text(h)} if refreshed else {}),
            "Value ($)": round(h["value"], 2), "Weight (%)": round(h["value"] / total * 100, 1),
            "Asset class": pf.ASSET_CLASS_LABELS[h["asset_class"]], "Type": h["asset_type"],
            "Sector": h["sector"] or "—",
            "Expense ratio (%)": h["expense_ratio_pct"],
        }
        for h in sorted(holdings, key=lambda h: -h["value"])
    ])
    with st.expander("Portfolio holdings", expanded=False, icon=":material/table:"):
        st.dataframe(table, width="stretch", hide_index=True,
                     column_config={"Price ($)": st.column_config.NumberColumn(format="dollar"),
                                    "Value ($)": st.column_config.NumberColumn(format="dollar")})
        _render_price_refresh(portfolio)

    _render_market_update(holdings)


def price_source_text(h: dict[str, Any]) -> str:
    """Where a holding's price came from, for the holdings table after a refresh."""
    if h.get("price_source") == "quote":
        return f"Quote, {h['quote_day']}"
    return "Cash, not priced" if h["asset_type"] == "cash" or h["asset_class"] == "cash" else "File price (no quote found)"


def _render_price_refresh(portfolio: dict[str, Any]) -> None:
    """Values the holdings at current quotes, only when asked."""
    priced = [h for h in portfolio["holdings"] if h["asset_type"] != "cash" and h["asset_class"] != "cash"]
    if not priced:
        return
    left = market_api.alpha_vantage_calls_left()
    if left is not None and len(priced) > left:
        st.warning(f"This portfolio has {len(priced)} tickers to price and Alpha Vantage has {left} calls left today, so some "
                   "prices will come from yfinance or a saved copy, and any holding with no quote keeps its file price.",
                   icon=":material/warning:")
    if st.button("Refresh prices", key="portfolio_refresh_prices", icon=":material/sync:",
                 help="Looks up a current quote for each holding (ticker symbols only, never your amounts)."):
        with st.spinner(f"Getting quotes for {len(priced)} holding{'' if len(priced) == 1 else 's'}..."):
            _set_loaded_portfolio(pf.refresh_prices(portfolio))
        st.rerun()
    if "priced_at" in portfolio:
        kept = [h["ticker"] for h in priced if h.get("price_source") != "quote"]
        labels = sorted({h["quote_label"] for h in priced if h.get("price_source") == "quote"})
        note = f"Prices refreshed {format_local_time(portfolio['priced_at'], user_timezone())}"
        note += f" ({'; '.join(labels)})." if labels else "."
        if kept:
            note += f" Kept the file price, as no quote was found: {', '.join(kept)}."
        st.caption(note)
    else:
        st.caption("Values use the prices in the portfolio as loaded. **Refresh prices** values them at current quotes.")


def _render_risk(portfolio: dict[str, Any]) -> None:
    """The past year's ups and downs beside an S&P 500 fund's, on a click: it looks up a year of prices for each holding."""
    st.markdown("##### :material/speed: Past ups and downs")
    key = pf.portfolio_key(portfolio)
    if st.button("Measure past risk", key="portfolio_measure_risk", icon=":material/query_stats:",
                 help="Looks up a year of prices for each holding (ticker symbols only, never your amounts)."):
        with st.spinner("Looking up a year of prices..."):
            st.session_state.portfolio_risk = {"key": key, "figures": pf.risk_figures(portfolio)}
    kept = st.session_state.get("portfolio_risk")
    if not kept or kept["key"] != key:
        st.caption("**Measure past risk** works out the volatility, largest drop and Sharpe ratio from the last year of "
                   "prices, and sets them beside a fund that follows the S&P 500.")
        return
    r = kept["figures"]
    benchmark = r["benchmark"] or {}
    tiles = ((f"Change, {r['months']} months", "change_pct", "{:+.1f}%"), ("Volatility (a year)", "volatility_pct", "{:.1f}%"),
             ("Largest drop", "largest_drop_pct", "{:.1f}%"), ("Sharpe ratio", "sharpe", "{:.2f}"))
    for col, (label, name, shape) in zip(st.columns(len(tiles)), tiles):
        value, other = r[name], benchmark.get(name)
        col.metric(label, "Not available" if value is None else shape.format(value),
                   None if other is None else f"S&P 500 fund: {shape.format(other)}", delta_color="off", delta_arrow="off", border=True)
    if r["comparison"]:
        st.plotly_chart(_comparison_figure(r["comparison"]), width="stretch", key="portfolio_risk_chart")
    st.markdown("\n".join(f"- {line}" for line in pf.risk_explanations(r)).replace("$", r"\$"))


def _render_profile_comparison(analysis: dict[str, Any]) -> None:
    st.markdown("##### :material/compare: Beside three sample mixes")
    st.caption("How this portfolio's mix compares with ClariFi's conservative, balanced and growth sample portfolios. "
               "They're illustrations of different mixes, not targets: the right mix depends on your goals, timeline and comfort with risk.")
    rows = pf.profile_comparison(analysis)
    st.plotly_chart(mix_chart(rows), width="stretch")
    percent = st.column_config.NumberColumn(format="%.0f%%")
    frame = pd.DataFrame([{"Asset class": r["asset_class"], "This portfolio": r["yours"],
                           **{k: v for k, v in r.items() if k not in ("asset_class", "yours")}} for r in rows])
    with st.expander("See the percentages"):
        st.dataframe(frame, hide_index=True, width="stretch",
                     column_config={c: percent for c in frame.columns if c != "Asset class"})


def _render_portfolio_analysis(a: dict[str, Any]) -> None:
    expense = a["expense"]["pct"]
    sectors = a["sectors"]["by_sector"]
    top_sector = next(iter(sectors.items()), None)
    has_funds = "fund" in a["by_type"]
    metric_row({
        "Diversification score": f"{a['diversification_score']:.0f} / 100",
        "Risk profile": a["risk_profile"].capitalize(),
        "Weighted expense ratio": "No funds" if not has_funds else "—" if expense is None else f"{expense:.2f}%",
        (f"Top sector: {top_sector[0]}" if top_sector else "Top sector"): f"{top_sector[1]:.0f}%" if top_sector else "—",
    })
    st.caption(
        "Diversification score is a teaching heuristic: 50 × min(1, (1 − Σ asset-class weight²) / 0.75) "
        "+ 50 × (1 − Σ single-stock weight²)."
    )
    st.markdown("\n".join(f"- {line}" for line in a["insights"]))
    _render_portfolio_explanation(a)
    render_ask_in_chat("Ask about this portfolio in Chat", PORTFOLIO_CHAT_QUESTION, key="portfolio")


def _render_portfolio_explanation(a: dict[str, Any]) -> None:
    """The Portfolio Analysis agent explains the finished figures above, only when asked. It's kept until
    the figures or the profile's risk tolerance or level change."""
    profile = st.session_state.profile
    key = (pf.portfolio_facts(a), profile.get("risk_tolerance"), profile.get("knowledge_level"))
    kept = st.session_state.get("portfolio_explanation")
    result = kept["result"] if kept and kept["key"] == key else None
    done = result is not None and result["data"].get("explanation") == "llm"   # a failure can be tried again
    if st.button("Explain my portfolio", key="portfolio_explain", type="primary", icon=":material/insights:", disabled=done,
                 help="Load or change a portfolio to get a new explanation." if done else
                 "Sends the percentages and your largest holding's ticker to the language model, never your amounts."):
        with st.spinner("Looking at your portfolio..."):
            found = _press("explain_portfolio", "Explain my portfolio", details={"portfolio_metrics": a},
                           portfolio=st.session_state.get("loaded_portfolio"))
        if found:
            st.session_state.portfolio_explanation = {"key": key, "result": found["portfolio"]}
        st.rerun()   # draw the button again, now disabled, or the permission question
    if found := _ask_permission("explain_portfolio"):
        st.session_state.portfolio_explanation = {"key": key, "result": found["portfolio"]}
        st.rerun()
    if result is None:
        st.caption("Choose **Explain my portfolio** to see what these figures mean together.")
    else:
        st.markdown(result["content"].replace("$", r"\$"))


def update_tickers(holdings: list[dict[str, Any]], limit: int) -> tuple[list[str], list[str]]:
    """(tickers for a market update, largest holding first; those left out by the limit). Cash and money-market
    holdings are skipped: their price doesn't move."""
    ranked = [h["ticker"] for h in sorted(holdings, key=lambda h: -h["value"]) if not _is_cash(h)]
    return ranked[:limit], ranked[limit:]


def _is_cash(holding: dict[str, Any]) -> bool:
    return holding["asset_type"] == "cash" or holding["asset_class"] == "cash"


TREND_WORKERS = 5


def _holding_trends(tickers: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """(each holding's prices and trends, the tickers with no prices). Plain lookups and calculations: the
    agent only explains the result."""
    def one(ticker: str) -> dict[str, Any] | None:
        try:
            history = market_api.get_history(ticker, holding=True)
        except market_api.MarketDataError:
            return None
        trend = holding_trend(history["days"], history["closes"])
        return trend and {"ticker": ticker, "source": history_label(history), **trend}

    with ThreadPoolExecutor(TREND_WORKERS) as pool:
        found = list(pool.map(one, tickers))
    return [r for r in found if r], [t for t, r in zip(tickers, found) if not r]


def _run_market_update(tickers: list[str]) -> dict[str, Any]:
    """Prices and trends worked out here, then explained by the Market Analysis agent, while the News
    Synthesizer agent gathers news. With no prices, only News runs."""
    rows, missing = _holding_trends(tickers)
    found = _press("market_update", "Get a market update for my holdings", details={"holding_trends": rows}, tickers=tickers,
                   agents=["market", "news"] if rows else ["news"], portfolio=st.session_state.get("loaded_portfolio"))
    update = {"tickers": tickers, "rows": rows, "missing": missing, "at": _utc_now()}
    return {**update, **_update_answers(found)} if found else {**update, "waiting": True}


def _update_answers(found: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {"market": found.get("market"), "news": found["news"], "waiting": False}


def _render_market_update(holdings: list[dict[str, Any]]) -> None:
    """Prices, trends and news for every holding, only when the user asks."""
    tickers, left_out = update_tickers(holdings, get_settings().portfolio_update_max_tickers)
    cash = [h["ticker"] for h in holdings if _is_cash(h)]
    with st.expander("Market update", expanded=False, icon=":material/trending_up:"):
        if not tickers:
            st.info("These holdings are all cash, so there's no market news to look up.", icon=":material/info:")
            return
        st.caption("See how each holding has moved and what's in the news about it. Only the ticker symbols are looked up, "
                   "never your amounts."
                   + (f" Covers your {len(tickers)} largest holdings; not included: {', '.join(left_out)}." if left_out else "")
                   + (f" Cash isn't included, because its price doesn't move: {', '.join(cash)}." if cash else ""))
        if st.button("Get market update", key="portfolio_market_update", type="primary", icon=":material/sync:"):
            with st.spinner(f"Looking up prices and news for {len(tickers)} holding{'' if len(tickers) == 1 else 's'}..."):
                st.session_state.portfolio_update = _run_market_update(tickers)
        update = st.session_state.get("portfolio_update")
        if not update or update["tickers"] != tickers:   # nothing yet, or it's about other holdings
            return
        if update["waiting"]:
            found = _ask_permission("market_update")
            if not found:
                return
            update |= _update_answers(found)
            st.rerun()
        rows, market, news = update["rows"], update["market"], update["news"]
        st.markdown("##### :material/show_chart: Prices and trends")
        if rows:
            percent = st.column_config.NumberColumn(format="%+.1f%%")
            st.dataframe(pd.DataFrame([{"Ticker": r["ticker"], "Latest close": r["price"], "Day": r["day"], **r["changes"],
                                        "Largest drop, 6 months": r["largest_drop"]} for r in rows]),
                         hide_index=True, width="stretch",
                         column_config={"Latest close": st.column_config.NumberColumn(format="dollar"), "Day": percent,
                                        **dict.fromkeys(rows[0]["changes"], percent),
                                        "Largest drop, 6 months": st.column_config.NumberColumn(format="%.1f%%")})
            st.markdown(holdings_facts(rows))
            st.markdown(market["content"].replace("$", r"\$"))
            notes = [f"No prices found for {', '.join(update['missing'])}."] if update["missing"] else []
            notes.append(f"Closing prices up to {max(r['as_of'] for r in rows)}, without dividends "
                         f"({'; '.join(sorted({r['source'] for r in rows}))}). They don't change the values in the tables above.")
            st.caption(" ".join(notes))
        else:
            st.markdown("I couldn't get prices for any of these holdings right now. Please try again later.")
        st.markdown("##### :material/newspaper: In the news")
        st.markdown(news["content"].replace("$", r"\$"))
        if news["citations"]:
            with st.popover("Sources", icon=":material/link:"):
                render_citations(news["citations"], key="market_update")
        st.caption(f"Updated {format_local_time(update['at'], user_timezone())}. Past moves and headlines don't tell you what comes next.")


def _try_sample() -> None:
    """The empty state's "Try a sample": load the sample named after the profile's risk tolerance (conservative,
    balanced or growth), with the Sample loader showing it."""
    samples = pf.sample_portfolios()
    risk = (st.session_state.get("profile") or {}).get("risk_tolerance") or "balanced"
    st.session_state.portfolio_mode = "Sample"
    st.session_state.portfolio_sample = risk if risk in samples else next(iter(samples))
    _load_selected_sample()


def _choose_upload() -> None:
    st.session_state.portfolio_mode = "Upload a file"


def _render_portfolio_empty() -> None:
    """Before a portfolio is loaded: a drawing and the two quickest ways in."""
    with st.container(border=True, key="portfolio_empty"):
        art.render_empty_state("portfolio", "No portfolio loaded yet",
                               "Try a sample to see how it works, or bring your own holdings: type them in or upload a file "
                               "with the loaders above.")
        with st.container(horizontal=True, gap="small"):
            st.button("Try a sample portfolio", icon=":material/science:", type="primary", on_click=_try_sample,
                      key="portfolio_try_sample")
            st.button("Upload your own", icon=":material/upload_file:", on_click=_choose_upload,
                      key="portfolio_choose_upload")


def _render_portfolio_tab() -> None:
    art.render_tab_header("portfolio")
    st.caption(
        "Load a portfolio (a sample, your own holdings typed in, or a file), then see its holdings, mix and analysis. "
        "Chat questions about your portfolio use the one loaded here."
    )
    portfolio = st.session_state.get("loaded_portfolio")
    # Folded away once a portfolio is loaded, so its figures are on the first screen; open again to show an error.
    with st.expander("Choose or change a portfolio", icon=":material/folder_open:",
                     expanded=not portfolio or bool(st.session_state.get("portfolio_errors"))):
        _render_portfolio_loaders()
    if portfolio:
        _render_loaded_portfolio(portfolio)
    else:
        _render_portfolio_empty()
    render_disclaimer(GENERAL_DISCLAIMER)


def _lookup_quote(symbol: str) -> dict[str, Any]:
    """Look a quote up for the Markets tab: ``{"quote": Quote}`` or ``{"level", "message"}``."""
    try:
        found: dict[str, Any] = {"quote": market_api.get_quote(symbol)}
    except market_api.InvalidSymbol:
        return {"level": "error", "message": f"`{symbol}` isn't a valid ticker symbol. Use letters, digits, '.' or '-', up to 10 characters."}
    except market_api.SymbolNotFound:
        return {"level": "warning", "message": f"No quote found for `{symbol}`. Check the ticker symbol."}
    except market_api.QuoteUnavailable:
        return {"level": "warning", "message": f"No quote is available for `{symbol}` right now: the market-data providers didn't answer and there's no saved copy. Please try again later."}
    try:
        found["history"] = market_api.get_history(symbol)
    except market_api.HistoryUnavailable:
        found["history"] = None   # the quote still shows
    try:
        found["fundamentals"] = market_api.get_fundamentals(symbol)
    except market_api.FundamentalsUnavailable:
        found["fundamentals"] = None
    return found


def _render_fundamentals(f: dict[str, Any] | None, price: float) -> None:
    """The key figures, each with a one-line explanation. Unknown figures read "not available", never zero."""
    st.markdown("#### Key figures")
    if not f:
        st.info("Key figures such as the P/E and dividend yield aren't available for this symbol right now.",
                icon=":material/info:")
        return
    values = fundamental_values(f)
    columns = st.container(key="key_figures").columns(len(values))   # the key is for the stylesheet
    for col, (key, value) in zip(columns, values.items()):
        with col:
            st.metric(FUNDAMENTAL_LABELS[key], value.capitalize() if value == NOT_AVAILABLE else value, border=True)
            st.caption(FUNDAMENTAL_EXPLANATIONS[key])
    where = range_position(price, f["week52_low"], f["week52_high"])
    notes = []
    if where is not None:
        notes.append(f"The latest price is {where:.0f}% of the way from the 52-week low to the high.")
    if f["range_from_closes"] and values["week52"] != NOT_AVAILABLE:
        notes.append("The 52-week range uses daily closing prices.")
    tz = user_timezone()
    fresh = f["freshness"]
    source = (f"offline copy as of {fresh['as_of']}, not live" if fresh["provider"] in ("snapshot", "sample_data")
              else history_label(f, lambda iso: format_local_time(iso, tz)))   # type: ignore[arg-type]
    notes.append(f"Source: {source}.")
    st.caption(" ".join(notes))


def _load_overview() -> dict[str, Any]:
    """Past prices for the broad funds in the overview (``MARKETS_TAB_FUNDS``). The latest
    price comes from them too: one lookup a fund, yfinance first, so opening the tab spends no Alpha Vantage quotes."""
    def one(sym: str) -> dict[str, Any] | None:
        try:
            return market_api.get_history(sym)
        except market_api.MarketDataError:
            return None

    with ThreadPoolExecutor(len(MARKETS_TAB_FUNDS)) as pool:   # each thread keeps this session's keys
        jobs = [pool.submit(contextvars.copy_context().run, one, sym) for sym in MARKETS_TAB_FUNDS]
        found = [job.result() for job in jobs]
    return {"histories": [h for h in found if h], "missing": [s for s, h in zip(MARKETS_TAB_FUNDS, found) if not h],
            "at": time.monotonic()}


def _render_overview() -> None:
    """The broad funds, looked up when the Markets tab is opened and again once the cached prices have expired."""
    st.markdown("#### Market overview")
    st.caption("No single number is \"the market\", so ClariFi shows five broad funds that follow large parts of it.")
    if st.session_state.get(TABS_KEY) != MARKETS_TAB:   # every tab's code runs each time; look up only for the open one
        return
    overview = st.session_state.get("markets_overview")
    if not overview or time.monotonic() - overview["at"] > get_settings().market_data_ttl_minutes * 60:
        with st.spinner("Looking up the five funds..."):
            overview = st.session_state.markets_overview = _load_overview()
    histories = overview["histories"]
    if histories:
        worst = max(histories, key=lambda h: ("live", "cached", "fallback").index(h["freshness"]["status"]))
        render_freshness_badge(worst["freshness"], worst.get("fetched_at"))
    tiles = st.container(key="market_overview").columns(len(MARKETS_TAB_FUNDS))   # the key is for the stylesheet
    for col, history in zip(tiles, histories):
        sym, closes = history["symbol"], history["closes"]
        trend = price_trend(history["days"], closes, 183)
        with col:
            st.metric(sym, f"${closes[-1]:,.2f}", f"{trend['change_pct']:+.1f}%", border=True,   # its colour is the line's too
                      delta_description="6 months" if trend["covers_span"] else f"since {trend['start_day']}",
                      chart_data=closes[trend["first_index"]:])
            st.caption(f"Follows {MARKETS_TAB_FUNDS[sym]}. {(closes[-1] / closes[-2] - 1) * 100:+.2f}% on {trend['end_day']}, "
                       "its latest trading day.")
    if overview["missing"]:
        st.warning(f"No prices are available right now for {', '.join(overview['missing'])}.")
    st.caption("One day's move says little about the long term. Prices can be delayed or end-of-day, and don't count dividends.")


COMPARE_PERIODS: dict[str, tuple[int, str]] = {"1M": (30, "1 month"), "6M": (183, "6 months"), "1Y": (365, "1 year")}
COMPARE_MAX = 3


def compare_symbols(text: str) -> tuple[list[str], list[str]]:
    """(valid symbols in order, without repeats; invalid entries) from text such as "AAPL, msft spy"."""
    symbols, invalid = [], []
    for raw in re.split(r"[\s,;]+", text.strip()):
        if not raw:
            continue
        try:
            sym = market_api.normalize_symbol(raw)
        except market_api.InvalidSymbol:
            invalid.append(raw)
            continue
        if sym not in symbols:
            symbols.append(sym)
    return symbols, invalid


def _load_comparison(symbols: list[str]) -> dict[str, Any]:
    histories, missing = {}, []
    for sym in symbols:
        try:
            histories[sym] = market_api.get_history(sym)
        except market_api.MarketDataError:
            missing.append(sym)
    return {"histories": histories, "missing": missing}


def _comparison_figure(comparison: dict[str, Any]) -> go.Figure:
    """One line per ticker, each starting at 100, on one axis. Colours follow the order typed."""
    fig = go.Figure()
    for i, (sym, values) in enumerate(comparison["series"].items()):
        fig.add_trace(go.Scatter(x=comparison["days"], y=values, name=sym, mode="lines",
                                 line=dict(color=CHART_PALETTE[i], width=2, dash=("solid", "dash", "dot")[i]),
                                 hovertemplate=f"{sym}: %{{y:.1f}}<extra></extra>"))
    fig.add_hline(y=100, line=dict(color="#94A3B8", width=1, dash="dot"))
    _chart_layout(fig, "Growth of 100, from the start of the period")
    fig.update_layout(hovermode="x unified", height=380, legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(showgrid=False, hoverformat="%b %d, %Y")
    fig.update_yaxes(nticks=6, automargin=True)
    return fig


def _render_comparison() -> None:
    st.markdown("#### Compare tickers")
    st.caption("Prices differ a lot from one ticker to the next, so each line starts at 100. A line at 110 has risen 10% since the start.")
    col_in, col_btn = st.columns([4, 1])
    with col_in:
        typed = st.text_input("Tickers to compare", placeholder="Two or three tickers, for example AAPL, MSFT, SPY",
                              key="markets_compare_input", label_visibility="collapsed")
    with col_btn:
        clicked = st.button("Compare", icon=":material/compare_arrows:", width="stretch", key="markets_compare_button")
    if clicked:
        symbols, invalid = compare_symbols(typed)
        if invalid:
            st.session_state.markets_compare = {"message": f"Not valid ticker symbols: {', '.join(invalid)}."}
        elif not 2 <= len(symbols) <= COMPARE_MAX:
            st.session_state.markets_compare = {"message": f"Enter two or three different tickers (you entered {len(symbols)})."}
        else:
            with st.spinner(f"Looking up a year of prices for {', '.join(symbols)}..."):
                st.session_state.markets_compare = {"symbols": symbols, **_load_comparison(symbols)}
    found = st.session_state.get("markets_compare")
    if not found:
        return
    if "message" in found:
        st.warning(found["message"])
        return
    if found["missing"]:
        st.warning(f"Past prices aren't available right now for {', '.join(found['missing'])}, so it's left out.")
    histories = found["histories"]
    if len(histories) < 2:
        return
    period = st.segmented_control("Comparison period", list(COMPARE_PERIODS), default="6M", key="markets_compare_period",
                                  label_visibility="collapsed") or "6M"
    comparison = rebased_comparison({s: (h["days"], h["closes"]) for s, h in histories.items()}, COMPARE_PERIODS[period][0])
    if not comparison:
        st.info("These tickers don't share enough trading days to compare.")
        return
    words = COMPARE_PERIODS[period][1] if comparison["covers_span"] else f"since {comparison['start_day']}"
    metric_row({f"{sym}, {words}": f"{change:+.1f}%" for sym, change in comparison["change_pct"].items()})
    st.plotly_chart(_comparison_figure(comparison), width="stretch", key="markets_compare_chart")
    st.caption("Daily closing prices, without dividends. A past trend doesn't tell you where prices go next, "
               "and a ticker that rose more also may have swung more on the way.")
    with st.expander("See the comparison as a table"):
        table = pd.DataFrame({"Day": comparison["days"], **comparison["series"]})[::-1]
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={s: st.column_config.NumberColumn(s, format="%.1f") for s in comparison["series"]})
    tz = user_timezone()
    sources = sorted({history_label(h, lambda iso: format_local_time(iso, tz)) for h in histories.values()})
    st.caption(f"{comparison['start_day']} to {comparison['end_day']} · " + "; ".join(sources))


TREND_PERIODS: dict[str, tuple[int, str]] = {   # button -> (calendar days, words)
    "1M": (30, "1 month"), "3M": (92, "3 months"), "6M": (183, "6 months"), "1Y": (365, "1 year")}
AVERAGE_DAYS = 50


def _trend_figure(history: dict[str, Any], first: int) -> go.Figure:
    """Daily closes from index ``first``, with their 50-day average. One axis; the average is dashed, so the
    two lines differ by more than colour."""
    days, average = history["days"][first:], moving_average(history["closes"], AVERAGE_DAYS)[first:]
    fig = go.Figure(go.Scatter(x=days, y=history["closes"][first:], name="Closing price", mode="lines",
                               line=dict(color=CHART_PALETTE[0], width=2), hovertemplate="$%{y:,.2f}"))
    if any(a is not None for a in average):
        fig.add_trace(go.Scatter(x=days, y=average, name=f"{AVERAGE_DAYS}-day average", mode="lines",
                                 line=dict(color=CHART_PALETTE[2], width=2, dash="dash"), hovertemplate="$%{y:,.2f}"))
    _chart_layout(fig, f"{history['symbol']} closing price")
    fig.update_layout(hovermode="x unified", showlegend=len(fig.data) > 1, height=380, legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(tickprefix="$", tickformat=",", nticks=6)   # starts near the lowest price, not at $0
    fig.update_xaxes(showgrid=False, hoverformat="%b %d, %Y")
    return fig


def _render_trend(history: dict[str, Any] | None) -> None:
    st.markdown("#### Price trend")
    if not history:
        st.info("Past prices aren't available for this symbol right now, so there's no trend to show.", icon=":material/show_chart:")
        return
    trends = {name: price_trend(history["days"], history["closes"], days) for name, (days, _) in TREND_PERIODS.items()}
    options = [name for name, t in trends.items() if t["covers_span"]]
    if "1Y" not in options:   # a shorter history (a new stock, or Alpha Vantage's 100 days) is shown whole
        options.append("All")
        trends["All"] = trends["1Y"]
    default = "6M" if "6M" in options else options[-1]
    if st.session_state.get("markets_period") not in options:
        st.session_state.markets_period = default
    period = st.segmented_control("Period", options, key="markets_period", label_visibility="collapsed") or default
    trend = trends[period]
    words = TREND_PERIODS[period][1] if period in TREND_PERIODS else f"since {trend['start_day']}"
    moved = {"up": "Up", "down": "Down", "flat": "About flat"}[trend["direction"]]
    metric_row({
        f"Change, {words}": {"value": f"{trend['change_pct']:+.1f}%", "help": rf"{moved}: from \${trend['start']:,.2f} on "
                             rf"{trend['start_day']} to \${trend['end']:,.2f} on {trend['end_day']}. Dividends aren't counted."},
        "Highest close": {"value": f"${trend['high']:,.2f}", "help": f"On {trend['high_day']}."},
        "Lowest close": {"value": f"${trend['low']:,.2f}", "help": f"On {trend['low_day']}."},
        "Largest drop": {"value": f"{trend['largest_drop_pct']:.1f}%", "help": "The biggest fall from a high to a later low "
                         "in this period. It shows how bumpy the ride was, even if the price ended higher."},
    })
    first = trend["first_index"]
    st.plotly_chart(_trend_figure(history, first), width="stretch", key="markets_trend_chart")
    st.caption(f"The {AVERAGE_DAYS}-day average smooths out daily ups and downs, so the direction is easier to see. A past trend "
               "doesn't tell you where the price goes next. The price axis doesn't start at zero, which makes moves look bigger.")
    with st.expander("See the prices as a table"):
        table = pd.DataFrame({"Day": history["days"][first:], "Close": history["closes"][first:]})[::-1]
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Close": st.column_config.NumberColumn("Closing price", format="dollar")})
    tz = user_timezone()
    st.caption(f"Daily closing prices up to {trend['end_day']} · {history_label(history, lambda iso: format_local_time(iso, tz))}")


def _get_ticker_news(symbol: str) -> dict[str, Any]:
    """The News Synthesizer agent on one ticker: ``{"symbol", "result"}`` or ``{"symbol", "message"}``."""
    try:
        sym = market_api.normalize_symbol(symbol)
    except market_api.InvalidSymbol:
        return {"symbol": symbol, "message": f"`{symbol}` isn't a valid ticker symbol."}
    return {"symbol": sym, "result": _press("recent_news", f"What's the recent news about {sym}?", tickers=[sym])["news"]}


def _render_ticker_news(news: dict[str, Any]) -> None:
    st.markdown(f"#### Recent news: {_md_escape(news['symbol'])}")
    if "message" in news:
        st.error(news["message"])
        return
    result = news["result"]
    if result["freshness"]:
        render_freshness_badge(result["freshness"], result["data"].get("fetched_at"))
    st.markdown(result["content"].replace("$", r"\$"))
    render_citations(result["citations"], key="ticker_news")
    st.caption(f"From the last {get_settings().news_ticker_days} days, when live news is available.")


def _render_markets_tab() -> None:
    art.render_tab_header("markets")
    settings = get_settings()
    if settings.source_mode("market") == "mock":
        st.caption("**Saved data:** quotes come from an offline file, with no network calls. Each one shows its trading day.")
    else:
        st.caption(
            f"Quotes from Alpha Vantage, with yfinance as a backup, kept for {settings.market_data_ttl_minutes} minutes. "
            "Free-tier quotes can be delayed or end-of-day, so the trading day is always shown."
        )

    _render_overview()
    st.divider()
    render_tab_note(MARKETS_CHAT_NOTE, ":material/forum:", "Chat tab", CHAT_TAB, key="markets_to_chat", label="Ticker symbol")
    col_in, col_btn, col_news = st.columns([3, 1, 1])
    with col_in:
        ticker_input = st.text_input(
            "Ticker symbol",
            label_visibility="collapsed",   # shown above, beside the note; kept here for screen readers
            value=st.session_state.market_lookup_symbol,
            placeholder="For example AAPL, MSFT, VTI, SPY, or BND",
            key="markets_ticker_input",
        )
    with col_btn:
        lookup_clicked = st.button("Look up", icon=":material/search:", width="stretch", type="primary")
    with col_news:
        news_clicked = st.button("Recent news", icon=":material/newspaper:", width="stretch", key="markets_news_button",
                                 help="Searches recent news about this ticker and sums it up.")

    cleaned = ticker_input.strip().upper().lstrip("$")
    if (lookup_clicked or news_clicked) and cleaned:
        if cleaned != st.session_state.get("market_shown_symbol"):   # never one ticker's quote beside another's news
            st.session_state.pop("market_lookup_result", None)
            st.session_state.pop("market_news", None)
        st.session_state.market_lookup_symbol = st.session_state.market_shown_symbol = cleaned
        if lookup_clicked:
            with st.spinner(f"Looking up {cleaned}..."):
                st.session_state.market_lookup_result = _lookup_quote(cleaned)
        else:
            with st.spinner(f"Looking for news about {cleaned}..."):
                st.session_state.market_news = _get_ticker_news(cleaned)

    result, news = st.session_state.get("market_lookup_result"), st.session_state.get("market_news")
    if result is None:
        if not news:
            art.render_empty_state("markets", "Look up a ticker",
                                   "Type a symbol such as AAPL, VTI or BND, then press Look up for its price and trend, "
                                   "or Recent news for what's being said about it.")
    elif "quote" not in result:
        (st.error if result["level"] == "error" else st.warning)(result["message"])
    else:
        quote = result["quote"]
        tz = user_timezone()
        render_freshness_badge(quote["freshness"], quote.get("fetched_at"))
        st.markdown(art.quote_head_html(quote["symbol"], quote["change"], quote["change_pct"], quote["trading_day"]),
                    unsafe_allow_html=True)
        metric_row(
            {
                "Price": f"${quote['price']:,.2f}",
                "Day change": (f"{quote['change']:+,.2f}", f"{quote['change_pct']:+.2f}%"),
                "Volume": f"{quote['volume']:,}" if quote.get("volume") is not None else "—",
            }
        )
        st.caption(f"Trading day {quote['trading_day']} · {source_label(quote, lambda iso: format_local_time(iso, tz))}")
    if news:   # above the trend, so a click shows its result without scrolling
        _render_ticker_news(news)
    if result and "quote" in result:
        _render_trend(result.get("history"))
        _render_fundamentals(result.get("fundamentals"), result["quote"]["price"])
        symbol = result["quote"]["symbol"]
        render_ask_in_chat(f"Ask about {symbol} in Chat", MARKETS_CHAT_QUESTION.format(symbol=symbol), key="markets")

    st.divider()
    _render_comparison()
    render_disclaimer(MARKET_DISCLAIMER)


GOAL_RISK_LABELS: dict[str, RiskTolerance] = {"Conservative": "conservative", "Balanced": "balanced", "Growth": "growth"}


def _default_return_pct(risk_label: str) -> float:
    """The risk level's default yearly return from config.yaml, in percent (5.0 for 0.05)."""
    return round(get_settings().default_return_by_risk[GOAL_RISK_LABELS[risk_label]] * 100, 2)


def _reset_goal_return() -> None:
    """A new risk level brings back its default return (the slider can override it again)."""
    st.session_state.goals_return_pct = _default_return_pct(st.session_state.goals_risk)


GOAL_TARGET_RANGE = (1000, 500000)   # the Target slider's range, in dollars; it stretches for a bigger profile goal
GOAL_SAVINGS_MAX = 500000
MAX_GOAL_ANALYSES = 10               # analyses kept per session, so going back to a goal costs no LLM call


def _profile_goals() -> list[dict[str, Any]]:
    return list((st.session_state.profile or {}).get("goals") or [])


def _goal_target_range() -> tuple[int, int]:
    """The Target slider's range, stretched to twice the largest profile goal when that's needed (a
    retirement target is often above the usual maximum)."""
    low, high = GOAL_TARGET_RANGE
    largest = max((g["target"] for g in _profile_goals()), default=0)
    return low, high if largest <= high else math.ceil(largest * 2 / 1000) * 1000


def _use_profile_goal() -> None:
    """Put the chosen profile goal on the sliders, fitted to their ranges."""
    goal = next((g for g in _profile_goals() if g["name"] == st.session_state.get("goals_profile_pick")), None)
    if goal is None:
        return
    low, high = _goal_target_range()
    st.session_state.goals_target = int(min(max(round(goal["target"]), low), high))
    st.session_state.goals_years = int(min(max(round(goal["years"]), 1), get_settings().goals_max_years))
    # What the sliders started from, so rounding to their steps isn't taken for a change by the user.
    st.session_state.goals_loaded = {"name": goal["name"], "target": st.session_state.goals_target,
                                     "years": st.session_state.goals_years}


def _changed_goal() -> dict[str, Any] | None:
    """The profile goal as the user has changed it on the sliders, or None if it's unchanged. A slider the
    user didn't move keeps the profile's exact value."""
    loaded = st.session_state.get("goals_loaded")
    goal = next((g for g in _profile_goals() if loaded and g["name"] == loaded["name"]), None)
    if goal is None:
        return None
    moved = {f: float(st.session_state[f"goals_{f}"]) for f in ("target", "years")
             if st.session_state.get(f"goals_{f}", loaded[f]) != loaded[f]}
    return {**goal, **moved} if moved else None


def _ask_about_changed_goal() -> None:
    """Have the app ask about the user's changes, unless they already said no to these same ones."""
    changed = _changed_goal()
    if changed and changed != st.session_state.get("goals_change_declined"):
        st.session_state.goals_change_ask = changed


def _switch_profile_goal() -> None:
    _ask_about_changed_goal()   # the next line puts another goal on the sliders
    st.session_state.goals_example = None
    _use_profile_goal()


# Examples that fill in the sliders. Every value stays editable.
GOAL_EXAMPLES: dict[str, dict[str, Any]] = {
    "Emergency fund": {"target": 15000, "years": 2, "savings": 1000,
                       "note": "About six months of essential spending at $2,500 a month, a common rule of thumb."},
    "Home purchase": {"target": 60000, "years": 5, "savings": 5000,
                      "note": "A 20% down payment on a $300,000 home."},
    "Retirement": {"target": 500000, "years": 30, "savings": 10000,
                   "note": "Enough to draw about $20,000 a year under the 4% rule of thumb, on top of any pension or Social Security."},
}
SCENARIOS: tuple[tuple[str, float], ...] = (("Cautious", 3.0), ("Moderate", 5.0), ("Optimistic", 7.0))
DEFAULT_INFLATION_PCT = 2.5
# Typical yearly swings (standard deviation, %) assumed for each risk tolerance in the simulation. Illustrations,
# not forecasts; the user can change them.
SWINGS_PCT: dict[str, float] = {"conservative": 5.0, "balanced": 10.0, "growth": 15.0}
SIMULATED_PATHS = 1000
SAVE_MORE = 1.2   # the "what if you saved more" tile: 20% more a month


def _use_example() -> None:
    """Put an example goal on the sliders. A profile goal on them is left as it is, and asked about if changed."""
    example = GOAL_EXAMPLES.get(st.session_state.get("goals_example") or "")
    if example is None:
        return
    _ask_about_changed_goal()
    st.session_state.goals_profile_pick = None
    st.session_state.pop("goals_loaded", None)   # an example isn't a profile goal, so there's nothing to save back
    for field in ("target", "years", "savings"):
        st.session_state[f"goals_{field}"] = example[field]


def _check_leaving_goals_tab(current: str) -> None:
    """Ask when the user opens another tab with unsaved changes to a goal."""
    previous = st.session_state.get("last_tab")
    st.session_state.last_tab = current
    if previous == GOALS_TAB and current != GOALS_TAB:
        _ask_about_changed_goal()


def _accept_goal_change() -> None:
    goal = st.session_state.pop("goals_change_ask", None)
    if not goal:
        return
    st.session_state.profile = profile_ui.with_goal(st.session_state.profile, goal, get_settings())
    for key in ("profile_inputs_seeded", "profile_goals_frame", "goals_change_declined"):
        st.session_state.pop(key, None)   # the Profile tab's table shows the change
    if st.session_state.get("goals_profile_pick") == goal["name"]:
        _use_profile_goal()
    else:   # another goal is open: keep its value, as the slider's range may have changed
        st.session_state.goals_target = st.session_state.goals_target
    log_event("goal_updated_from_goals_tab")   # never its name or amounts


def _decline_goal_change() -> None:
    """Keep the profile. The sliders keep the user's numbers, and these same ones aren't asked about again."""
    goal = st.session_state.pop("goals_change_ask", None)
    if goal:
        st.session_state.goals_change_declined = goal


@st.dialog("Update your profile?", icon=":material/flag:", on_dismiss=_decline_goal_change)
def _goal_change_dialog(goal: dict[str, Any]) -> None:
    saved = next(g for g in _profile_goals() if g["name"] == goal["name"])
    lines = []
    if goal["target"] != saved["target"]:
        lines.append(rf"- Target: \${saved['target']:,.0f} → **\${goal['target']:,.0f}**")
    if goal["years"] != saved["years"]:
        lines.append(f"- Timeline: {_timeline_text(saved['years'])} → **{_timeline_text(goal['years'])}**")
    st.markdown(f"You changed **{_md_escape(goal['name'])}** on the Goals tab:\n\n" + "\n".join(lines))
    st.caption("Your profile keeps a goal's target and timeline, not its savings or return.")
    yes, no = st.columns(2)
    with yes:
        accepted = st.button("Yes, update it", type="primary", key="goal_change_yes", on_click=_accept_goal_change,
                             width="stretch")
    with no:
        declined = st.button("No, keep it as is", key="goal_change_no", on_click=_decline_goal_change, width="stretch")
    if accepted or declined:
        st.rerun()   # closes the dialog and redraws the tabs


def _render_goals_tab() -> None:
    settings = get_settings()
    art.render_tab_header("goals")
    st.caption(
        "Set a target and a timeline to see the monthly saving needed. Your risk tolerance sets the "
        "assumed return; move the return slider to use your own."
    )
    st.caption(GOALS_SCOPE_NOTE)
    render_tab_note(GOALS_CHAT_NOTE, ":material/forum:", "Chat tab", CHAT_TAB, key="goals_to_chat")
    st.caption(GOALS_CHAT_EXAMPLE)

    if "goals_risk" not in st.session_state:
        profile_risk = (st.session_state.profile or {}).get("risk_tolerance") or "balanced"
        st.session_state.goals_risk = next(k for k, v in GOAL_RISK_LABELS.items() if v == profile_risk)
    if "goals_return_pct" not in st.session_state:
        st.session_state.goals_return_pct = _default_return_pct(st.session_state.goals_risk)

    goals = _profile_goals()
    if goals:
        if "goals_profile_pick" not in st.session_state:
            st.session_state.goals_profile_pick = goals[0]["name"]
            _use_profile_goal()
        st.selectbox("Start from a goal in your profile", [g["name"] for g in goals], key="goals_profile_pick",
                     on_change=_switch_profile_goal, placeholder="Showing an example below")
        picked = next((g for g in goals if g["name"] == st.session_state.goals_profile_pick), None)
        if picked and (round(picked["target"]) != st.session_state.get("goals_target")
                       or round(picked["years"]) != st.session_state.get("goals_years")):
            st.caption(f"Your profile says ${picked['target']:,.0f} in {picked['years']:g} years; the sliders show "
                       "the nearest values they allow, or your own changes.")
    st.session_state.setdefault("goals_target", 50000)
    st.session_state.setdefault("goals_years", 5)
    st.session_state.setdefault("goals_savings", 0)
    st.pills("Or start from an example", list(GOAL_EXAMPLES), key="goals_example", on_change=_use_example)
    if example := GOAL_EXAMPLES.get(st.session_state.get("goals_example") or ""):
        st.caption(f"Example: {example['note']} Change any value to fit your own plan.".replace("$", r"\$"))

    low, high = _goal_target_range()
    col1, col2 = st.columns(2)
    with col1:
        target = st.slider("Target amount", min_value=low, max_value=high, step=1000, format="dollar",
                           key="goals_target")
        years = st.slider("Timeline (years)", min_value=1, max_value=settings.goals_max_years, step=1,
                          key="goals_years")
    with col2:
        savings = st.slider("Current savings", min_value=0, max_value=GOAL_SAVINGS_MAX, step=1000, format="dollar",
                            key="goals_savings")
        risk_label = st.radio("Risk tolerance", options=list(GOAL_RISK_LABELS), key="goals_risk",
                              horizontal=True, on_change=_reset_goal_return)
    return_pct = st.slider("Expected annual return", min_value=0.0,
                           max_value=round(settings.goals_max_return * 100, 2), step=0.5, format="%.1f%%",
                           key="goals_return_pct")
    default_pct = _default_return_pct(risk_label)
    st.caption(
        f"Default for {risk_label.lower()}: {default_pct:g}% a year."
        + ("" if return_pct == default_pct else f" You're using your own assumption, {return_pct:g}%.")
    )

    rate = float(return_pct) / 100.0
    monthly = required_monthly_contribution(float(target), float(savings), rate, int(years))
    rows = projection_series(float(savings), monthly, rate, int(years))
    final_row = rows[-1]
    real_col, inflation_col = st.columns([1, 1])
    with real_col:
        real = st.toggle("Show in today's money", key="goals_real",
                         help="Prices rise over time, so a future dollar buys less. This shows what the amounts would buy today.")
    with inflation_col:
        inflation_pct = st.number_input("Inflation (% a year)", min_value=0.0, max_value=10.0, step=0.5,
                                        value=DEFAULT_INFLATION_PCT, key="goals_inflation", disabled=not real)
    inflation = float(inflation_pct) / 100 if real else 0.0
    ring_col, figures_col = st.columns([1, 4], vertical_alignment="center")
    with ring_col:
        art.render_goal_ring(float(savings), float(target))
    with figures_col, st.container(key="goal_headline"):
        metric_row(
            {
                "Monthly saving needed": {"value": f"${monthly:,.2f}", "help": "What to put aside every month to reach "
                                          "the target on time, if the assumed return holds."},
                "Total contributed": {"value": f"${final_row['contributed']:,.0f}", "help": "Your own money: what you've "
                                      "already saved plus every monthly amount."},
                "Growth": {"value": f"${final_row['growth']:,.0f}", "help": "What your money could earn along the way. "
                           "It builds slowly at first and isn't guaranteed."},
                **({"Target in today's money": {
                    "value": f"${todays_money(float(target), int(years), inflation):,.0f}",
                    "help": f"What ${float(target):,.0f} in {int(years)} years would buy today, if prices rise {inflation_pct:g}% a year."}}
                   if real else {}),
            }
        )
    if real:
        st.caption(f"In today's money, at {inflation_pct:g}% inflation a year: the charts below show what each amount would buy today. "
                   "Save for the target as written; inflation is why it may need to grow over time.")
    if monthly == 0:
        st.success(f"Your current savings could reach the target on their own at {return_pct:g}% a year, if the return holds.")
    if years < settings.goals_short_timeline_years:
        st.warning(
            f"A short timeline calls for caution: with less than {settings.goals_short_timeline_years:g} years to go, "
            "a market drop may not have time to recover before you need the money.",
            icon=":material/warning:",
        )

    _render_goal_analysis(build_goal_plan(
        target=float(target), years=int(years), current_savings=float(savings), annual_return=rate,
        risk=GOAL_RISK_LABELS[risk_label],
        name=st.session_state.get("goals_profile_pick") or st.session_state.get("goals_example") or ""))

    df = pd.DataFrame(rows)
    if real:   # each year's amounts in today's money
        factor = [todays_money(1.0, y, inflation) for y in df["year"]]
        for column in ("contributed", "growth", "balance"):
            df[column] = df[column] * factor
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["year"],
            y=df["contributed"],
            name="Your contributions",
            marker_color=CHART_PALETTE[0],
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["year"],
            y=df["growth"],
            name="Growth",
            marker_color=CHART_PALETTE[2],
        )
    )
    fig.update_layout(
        barmode="stack",
        title="Year-by-year balance: contributions and growth",
        xaxis_title="Year",
        yaxis_title="Balance ($)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=24, l=24, r=16),
        legend=dict(orientation="h", y=-0.2),   # below the plot: above it, the legend ran into the title
    )
    if real:
        fig.update_layout(title="Year-by-year balance in today's money", yaxis_title="Balance (today's $)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Returns aren't guaranteed: real markets rise and fall from year to year, so this is an illustration, not a promise.")
    _render_scenarios(float(target), int(years), float(savings), monthly, inflation)
    _render_simulation(float(target), int(years), float(savings), monthly, rate, GOAL_RISK_LABELS[risk_label], inflation)
    render_disclaimer(GENERAL_DISCLAIMER)


def scenario_rows(target: float, years: int, savings: float, monthly: float, rates_pct: dict[str, float],
                  inflation: float = 0.0) -> dict[str, list[float]]:
    """Balance at the start and end of each year under each return, saving ``monthly``; in today's money when
    ``inflation`` is above 0."""
    out = {}
    for label, pct in rates_pct.items():
        balances = [savings] + [r["balance"] for r in projection_series(savings, monthly, pct / 100, years)]
        out[label] = [todays_money(b, y, inflation) for y, b in enumerate(balances)]
    return out


def _render_scenarios(target: float, years: int, savings: float, monthly: float, inflation: float) -> None:
    """The same monthly saving under a cautious, a moderate and an optimistic return, on one chart."""
    st.markdown("#### :material/stacked_line_chart: Return scenarios")
    st.caption(f"Nobody knows the return in advance. This keeps the monthly saving above, \\${monthly:,.2f}, and shows "
               "where it could lead at three different yearly returns. Change them to try your own.")
    rates: dict[str, float] = {}
    for col, (label, default) in zip(st.columns(len(SCENARIOS)), SCENARIOS):
        with col:
            rates[label] = float(st.number_input(f"{label} return (%)", min_value=0.0, max_value=15.0, step=0.5,
                                                 value=default, key=f"goals_scenario_{label.lower()}"))
    series = scenario_rows(target, years, savings, monthly, rates, inflation)
    goal_line = todays_money(target, years, inflation)
    metric_row({f"{label}, {rates[label]:g}%": {"value": f"${values[-1]:,.0f}",
                                                "delta": f"{values[-1] - goal_line:+,.0f} vs target"}
                for label, values in series.items()})
    fig = go.Figure()
    for i, (label, values) in enumerate(series.items()):
        fig.add_trace(go.Scatter(x=list(range(years + 1)), y=values, name=f"{label} ({rates[label]:g}%)", mode="lines",
                                 line=dict(color=CHART_PALETTE[i], width=2, dash=("dot", "solid", "dash")[i]),
                                 hovertemplate=f"{label}: $%{{y:,.0f}}<extra></extra>"))
    fig.add_hline(y=goal_line, line=dict(color="#94A3B8", width=1, dash="dot"),
                  annotation_text="Target" + (" in today's money" if inflation else ""), annotation_position="top left")
    _chart_layout(fig, "Balance under three returns" + (" (today's money)" if inflation else ""))
    fig.update_layout(hovermode="x unified", height=360, legend=dict(orientation="h", y=-0.2),
                      xaxis_title="Year", yaxis_title="Balance ($)")
    fig.update_yaxes(tickprefix="$", tickformat=",", automargin=True)
    st.plotly_chart(fig, width="stretch", key="goals_scenarios_chart")
    with st.expander("See the scenarios as a table"):
        st.dataframe(pd.DataFrame({"Year": list(range(years + 1)), **series}), hide_index=True, width="stretch",
                     column_config={label: st.column_config.NumberColumn(format="dollar", step=1) for label in series})
    st.caption("Real returns change from year to year; these lines assume the same return every year.")


def _render_simulation(target: float, years: int, savings: float, monthly: float, rate: float, risk: str,
                       inflation: float) -> None:
    """How often the plan reaches its target when returns vary from month to month: the chance, and a shaded range."""
    st.markdown("#### :material/casino: Chance of reaching your goal")
    st.caption(f"Real returns jump around. This plays out {SIMULATED_PATHS:,} made-up futures for the monthly saving above, "
               f"\\${monthly:,.2f}: returns average {rate * 100:g}% a year but vary at random.")
    swings = float(st.number_input("Typical swings (% a year)", min_value=0.0, max_value=40.0, step=1.0, value=SWINGS_PCT[risk],
                                   key=f"goals_swings_{risk}", help="How far a year's return typically lands from the average. "
                                   "Mixes with more stocks swing more. The starting value follows your risk tolerance."))
    found = goal_simulation(target, savings, monthly, rate, swings / 100, years, SIMULATED_PATHS)
    bands = [{**b, **{k: todays_money(b[k], b["year"], inflation) for k in ("low", "middle", "high")}} for b in found["bands"]]
    end = bands[-1]
    tiles: dict[str, Any] = {
        "Reached the target": {"value": f"{found['chance']:.0%}", "help": "The share of the made-up futures that end at the target or above."},
        "Middle result": {"value": f"${end['middle']:,.0f}", "help": "Half of the futures end above this, and half below."},
        "Poor result": {"value": f"${end['low']:,.0f}", "help": "One future in ten ends below this."},
    }
    if monthly > 0:
        more = goal_simulation(target, savings, monthly * SAVE_MORE, rate, swings / 100, years, SIMULATED_PATHS)["chance"]
        tiles["If you save 20% more"] = {"value": f"{more:.0%}", "help": f"The share that reach the target if you save ${monthly * SAVE_MORE:,.2f} a month."}
    metric_row(tiles)

    x = [b["year"] for b in bands]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[b["high"] for b in bands], mode="lines", line=dict(width=0), showlegend=False,
                             hovertemplate="1 in 10 above: $%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=[b["low"] for b in bands], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(15, 118, 110, 0.32)", name="8 in 10 futures",
                             hovertemplate="1 in 10 below: $%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=[b["middle"] for b in bands], mode="lines", name="Middle result",
                             line=dict(color=CHART_PALETTE[0], width=2), hovertemplate="Middle: $%{y:,.0f}<extra></extra>"))
    in_today = " in today's money" if inflation else ""
    fig.add_hline(y=todays_money(target, years, inflation), line=dict(color="#94A3B8", width=1, dash="dot"),
                  annotation_text="Target" + in_today, annotation_position="top left")
    _chart_layout(fig, "Range of possible balances" + in_today)
    fig.update_layout(hovermode="x unified", height=360, legend=dict(orientation="h", y=-0.2),
                      xaxis_title="Year", yaxis_title="Balance ($)")
    fig.update_yaxes(tickprefix="$", tickformat=",", automargin=True)
    st.plotly_chart(fig, width="stretch", key="goals_simulation_chart")
    with st.expander("See the range as a table"):
        frame = pd.DataFrame(bands).rename(columns={"year": "Year", "low": "1 in 10 below", "middle": "Middle", "high": "1 in 10 above"})
        st.dataframe(frame, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="dollar", step=1) for c in frame.columns if c != "Year"})
    st.caption("An illustration, not a forecast. It assumes the average return and swings above, the same saving every month, and no "
               "fees or taxes. Real markets can have worse runs than this. The chance is often near or below 50%, because the "
               "monthly saving above is only just enough if returns are average.")


def _render_goal_analysis(plan: dict[str, Any]) -> None:
    """"What this means": the Goal Planning agent explains the goal, only when asked. Results are
    kept per goal, so going back to one already analyzed shows it again without another LLM call."""
    analyses: dict[tuple, dict] = st.session_state.setdefault("goals_analyses", {})
    key = tuple(plan[k] for k in ("name", "target", "years", "current_savings", "annual_return", "risk"))
    result = analyses.get(key)
    done = result is not None and result["data"].get("explanation") == "llm"   # a fallback can be tried again

    st.markdown("#### :material/lightbulb: What this means")
    if st.button("Explain my plan", key="goals_analyze", type="primary", icon=":material/insights:", disabled=done,
                 help="Change any part of the goal to get a new explanation." if done else None):
        with st.spinner("Looking at your goal..."):
            result = _press("explain_plan", "Explain my plan", details={"goal": plan})["goals"]
        analyses.pop(key, None)
        analyses[key] = result
        while len(analyses) > MAX_GOAL_ANALYSES:
            analyses.pop(next(iter(analyses)))
        st.rerun()   # draw the button again, now disabled
    render_ask_in_chat("Ask about this goal in Chat", goal_chat_question(plan), key="goals")
    if result is None:
        st.caption("You've changed the goal since the last explanation. When it looks right, choose **Explain my plan**."
                   if analyses else
                   "Adjust the goal until it looks right, then choose **Explain my plan** for a plain-language explanation.")
        return
    st.markdown(result["content"].replace("$", r"\$"))
    if plan["what_ifs"]:
        st.markdown("**What would change your monthly saving**")
        st.table(pd.DataFrame([{"If you…": w["change"].replace("$", r"\$"),
                                "Monthly saving": rf"\${w['monthly']:,.2f}",
                                "Difference": what_if_difference(w).replace("$", r"\$")}
                               for w in plan["what_ifs"]]).set_index("If you…"))


def main() -> None:
    st.set_page_config(
        page_title="ClariFi — Your AI Financial Literacy Coach",
        page_icon=":material/analytics:",
        layout="wide",
    )
    write_config_report_once()
    log_startup_once()
    _init_session_state()
    _resend_seeded_inputs()
    keys_panel.use_session_keys()   # first, before anything can call a service
    inject_brand_styles()
    _render_sidebar()
    render_brand_header()

    settings = get_settings()
    show_admin = admin.admin_unlocked(settings)   # the sidebar has run, so an unlock just now counts
    # The Profile tab comes first and is the gate: the rest appear once a profile is saved.
    # Then a beginner's order: ask, learn, plan, review holdings, then watch markets.
    sections = [(PROFILE_TAB, profile_ui.render_profile_tab)]
    if profile_ui.is_saved():
        sections += [
            (CHAT_TAB, _render_chat_tab),
            (KNOWLEDGE_TAB, knowledge.render_knowledge_tab),
            (GOALS_TAB, _render_goals_tab),
            (PORTFOLIO_TAB, _render_portfolio_tab),
            (MARKETS_TAB, _render_markets_tab),
        ]
    if show_admin:   # the operator's view doesn't depend on a profile
        sections.append((":material/admin_panel_settings: Admin", lambda: admin.render_admin_tab(settings)))
    labels = [label for label, _ in sections]
    if st.session_state.get(TABS_KEY) not in labels:   # the open tab has gone, such as Admin after locking
        st.session_state.pop(TABS_KEY, None)
    _check_leaving_goals_tab(st.session_state.get(TABS_KEY) or labels[0])
    # Tracked tabs, so a link can open one by setting TABS_KEY.
    for tab, render in zip(st.tabs(labels, key=TABS_KEY, on_change="rerun"), (r for _, r in sections)):
        with tab:
            render()
    if st.session_state.get("goals_change_ask"):
        _goal_change_dialog(st.session_state.goals_change_ask)
    st.session_state.run_finished = True


if __name__ == "__main__":
    main()
