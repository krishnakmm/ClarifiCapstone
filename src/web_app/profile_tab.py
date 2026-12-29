"""The Profile tab: who the user is, and the gate that unlocks the rest of the app.

There's no login. Until a profile is saved, the app shows only this tab. The profile (name, knowledge
level, risk tolerance and a table of goals) then reaches every agent. Reset the whole session, except the Admin view's own state, and locks the app again.

The pure checks (``build_profile`` and its helpers) don't touch Streamlit, so they're tested directly.
"""
from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from src.core.base_agent import NAME_RE
from src.core.config import Settings, get_settings
from src.core.disclaimers import GENERAL_DISCLAIMER
from src.core.logger import log_event
from src.core.state import KnowledgeLevel, ProfileGoal, RiskTolerance, UserProfile, default_profile
from src.web_app import illustrations as art
from src.web_app.components import render_disclaimer

LEVEL_OPTIONS: tuple[tuple[str, KnowledgeLevel, str], ...] = (
    ("Beginner", "beginner", "Defines every financial term and includes an everyday example."),
    ("Intermediate", "intermediate", "Keeps explanations concise and skips basic definitions."),
)

RISK_OPTIONS: tuple[tuple[str, RiskTolerance, str], ...] = (
    ("Conservative", "conservative", "Prioritizes capital preservation with steadier, lower returns."),
    ("Balanced", "balanced", "Blends growth and stability for medium-to-long timelines."),
    ("Growth", "growth", "Accepts larger market swings in pursuit of higher long-term growth."),
)

GOAL_COLUMNS = ("name", "target", "years")

SAMPLE_PROFILE: UserProfile = {
    "name": "Alex",
    "knowledge_level": "beginner",
    "risk_tolerance": "balanced",
    "source": "profile",
    "goals": [{"name": "Emergency fund", "target": 10000.0, "years": 2.0}],
}

NOT_ADVICE_NOTE = ":material/info: Used only to tailor explanations, never to give personal advice."

# Session keys of the Goals tab that start from the profile: cleared when the profile changes.
GOALS_TAB_KEYS = ("goals_risk", "goals_return_pct", "goals_target", "goals_years", "goals_profile_pick",
                  "goals_analyses", "goals_loaded", "goals_change_declined", "goals_change_ask")
# Session keys a reset keeps: the Admin view's unlock and its own widgets.
KEEP_ON_RESET = ("admin_",)


class ProfileError(ValueError):
    """The profile can't be saved. ``problems`` lists every reason, each one fixable."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


# --------------------------------------------------------------------------- checks (no Streamlit)


def md_escape(text: str) -> str:
    """User text shown as itself in Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$])", r"\\\1", text)


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or (isinstance(value, str) and not value.strip())


def check_name(raw: Any, max_chars: int) -> tuple[str, list[str]]:
    """(the name, problems). Letters, with spaces, dots, apostrophes or hyphens between them."""
    name = " ".join(str(raw or "").split())
    if not name:
        return "", ["Enter your name (a first name or a nickname is fine)."]
    if len(name) > max_chars:
        return name, [f"Keep your name to {max_chars} characters or fewer."]
    if not NAME_RE.fullmatch(name):
        return name, ["Use letters for your name; spaces, hyphens, apostrophes and dots are fine between them."]
    return name, []


def check_goals_list(rows: list[Mapping[str, Any]], settings: Settings) -> tuple[list[ProfileGoal], list[str]]:
    """(goals, problems) from the goal rows. Fully blank rows are skipped; at least one goal is needed."""
    filled = [r for r in rows if not all(_blank(r.get(c)) for c in GOAL_COLUMNS)]
    if not filled:
        return [], ["Add at least one goal: a name, a target amount and a time horizon."]
    problems: list[str] = []
    if len(filled) > settings.profile_max_goals:
        problems.append(f"Keep to {settings.profile_max_goals} goals or fewer.")
    goals: list[ProfileGoal] = []
    for i, row in enumerate(filled, start=1):
        name = " ".join(str(row.get("name") or "").split()) if not _blank(row.get("name")) else ""
        target, years = row.get("target"), row.get("years")
        if not name:
            problems.append(f"Goal {i}: give it a name, such as *Emergency fund*.")
        elif len(name) > settings.profile_max_name_chars:
            problems.append(f"Goal {i}: keep the name to {settings.profile_max_name_chars} characters or fewer.")
        if _blank(target) or not isinstance(target, (int, float)) or target <= 0:
            problems.append(f"Goal {i}: the target amount must be above $0.")
        if _blank(years) or not isinstance(years, (int, float)) or not round(1 / 12, 2) <= years <= settings.goals_max_years:
            problems.append(f"Goal {i}: the time horizon must be between 1 month (0.08) and {settings.goals_max_years} years.")
        if not problems:
            goals.append({"name": name, "target": float(target), "years": round(float(years), 2)})
    return (goals if not problems else []), problems


def build_profile(*, name: Any, level: Any, risk: Any, rows: list[Mapping[str, Any]],
                  settings: Settings | None = None) -> UserProfile:
    """A complete profile from the form's values, or ``ProfileError`` listing everything to fix."""
    settings = settings or get_settings()
    clean_name, problems = check_name(name, settings.profile_max_name_chars)
    if level not in {v for _, v, _ in LEVEL_OPTIONS}:
        problems.append("Choose your knowledge level.")
    if risk not in {v for _, v, _ in RISK_OPTIONS}:
        problems.append("Choose your risk tolerance.")
    goals, more = check_goals_list(rows, settings)
    problems += more
    if problems:
        raise ProfileError(problems)
    return {"name": clean_name, "knowledge_level": level, "risk_tolerance": risk, "source": "profile",
            "goals": goals}


def goal_offer_action(profile: Mapping[str, Any], goal: Mapping[str, Any], settings: Settings) -> str | None:
    """What saving a goal worked out in chat would do: ``"add"`` it, ``"update"`` the goal with the
    same name, nothing because the profile is ``"full"``, or None when it already says the same."""
    goals = profile.get("goals") or []
    same = next((g for g in goals if str(g["name"]).casefold() == str(goal["name"]).casefold()), None)
    if same:
        unchanged = (round(same["target"], 2), round(same["years"], 2)) == (round(goal["target"], 2), round(goal["years"], 2))
        return None if unchanged else "update"
    return "full" if len(goals) >= settings.profile_max_goals else "add"


def with_goal(profile: UserProfile, goal: Mapping[str, Any], settings: Settings) -> UserProfile:
    """The profile with this goal added, or in place of the one with the same name. It passes the same checks
    as the Profile tab's table, or raises ``ProfileError``."""
    new = {c: goal[c] for c in GOAL_COLUMNS}
    goals = [dict(g) for g in profile.get("goals") or []]
    index = next((i for i, g in enumerate(goals) if g["name"].casefold() == new["name"].casefold()), None)
    if index is None:
        goals.append(new)
    else:
        goals[index] = {**new, "name": goals[index]["name"]}   # keep the user's own spelling
    checked, problems = check_goals_list(goals, settings)
    if problems:
        raise ProfileError(problems)
    return {**profile, "goals": checked}


def profile_summary(profile: Mapping[str, Any]) -> str:
    """One line, such as "Beginner · Balanced · 1 goal"."""
    level = next((label for label, v, _ in LEVEL_OPTIONS if v == profile.get("knowledge_level")), "—")
    risk = next((label for label, v, _ in RISK_OPTIONS if v == profile.get("risk_tolerance")), "—")
    count = len(profile.get("goals") or [])
    return f"{level} · {risk} · {count} goal" + ("" if count == 1 else "s")


# --------------------------------------------------------------------------- session


def is_saved() -> bool:
    """Whether the user has saved a profile this session: the gate for every other tab."""
    return bool(st.session_state.get("profile_saved"))


def _save(profile: UserProfile, *, sample: bool) -> None:
    st.session_state.profile = profile
    st.session_state.profile_saved = True
    st.session_state.pop("profile_errors", None)
    for key in ("profile_change_offer", "goal_offer", "goal_saved_note"):
        st.session_state.pop(key, None)
    for key in GOALS_TAB_KEYS:          # the Goals tab starts again from the new profile
        st.session_state.pop(key, None)
    # Never the name: rule 8 keeps personal details out of logs.
    log_event("profile_saved", sample=sample, knowledge_level=profile["knowledge_level"],
              risk_tolerance=profile["risk_tolerance"], goals=len(profile["goals"]))


def use_sample_profile() -> None:
    """The one-click shortcut: save the sample profile and show it in the form."""
    _save(copy.deepcopy(SAMPLE_PROFILE), sample=True)
    _forget_inputs()


def reset_session() -> None:
    """Start over: clear the profile, chat, portfolio and every tab's inputs, keeping only the
    Admin view's own state. The app locks again until a new profile is saved."""
    for key in list(st.session_state.keys()):
        if not str(key).startswith(KEEP_ON_RESET):
            del st.session_state[key]
    log_event("profile_reset")


def _forget_inputs() -> None:
    """Drop the form's widget values so they're filled again from the saved profile."""
    for key in [k for k in st.session_state if str(k).startswith("profile_") and k not in ("profile_saved",)]:
        del st.session_state[key]


def _goals_frame(goals: list[Mapping[str, Any]]) -> pd.DataFrame:
    rows = [{c: g.get(c) for c in GOAL_COLUMNS} for g in goals] or [dict.fromkeys(GOAL_COLUMNS)]
    frame = pd.DataFrame(rows, columns=list(GOAL_COLUMNS))
    frame["name"] = frame["name"].astype(object)
    for c in ("target", "years"):
        frame[c] = pd.to_numeric(frame[c])
    return frame


def _seed_inputs(profile: Mapping[str, Any]) -> None:
    """Fill the form from the profile once (after a save, a sample or a reset)."""
    if st.session_state.get("profile_inputs_seeded"):
        return
    st.session_state.profile_inputs_seeded = True
    st.session_state.profile_name_input = profile.get("name") or ""
    st.session_state.profile_level_input = next(
        (label for label, v, _ in LEVEL_OPTIONS if v == profile.get("knowledge_level")), LEVEL_OPTIONS[0][0])
    st.session_state.profile_risk_input = next(
        (label for label, v, _ in RISK_OPTIONS if v == profile.get("risk_tolerance")), None)
    if "profile_goals_frame" not in st.session_state:
        st.session_state.profile_goals_frame = _goals_frame(profile.get("goals") or [])
    st.session_state.profile_editor_version = st.session_state.get("profile_editor_version", 0) + 1


# --------------------------------------------------------------------------- rendering


def render_profile_tab() -> None:
    settings = get_settings()
    saved = is_saved()
    profile = st.session_state.get("profile") or default_profile()
    _seed_inputs(profile)

    art.render_tab_header("profile")
    if not saved:
        st.info(
            "**Welcome to ClariFi.** Tell us a little about yourself so every answer fits you. "
            "The other tabs open once you save your profile.",
            icon=":material/lock:",
        )
        st.button("Try a sample profile", icon=":material/bolt:", key="profile_use_sample",
                  on_click=use_sample_profile,
                  help="Fills in Alex · Beginner · Balanced · Emergency fund $10,000 in 2 years, and unlocks the app.")
    else:
        st.success(f"Profile saved for this session, **{md_escape(profile.get('name') or '')}**: "
                   f"{profile_summary(profile)}. Ask your first question on the **Chat** tab.",
                   icon=":material/check_circle:")

    # Two cards: who you are, then what you're working toward.
    with st.container(border=True):
        st.markdown("#### :material/badge: About you")
        st.text_input("Your name", key="profile_name_input", max_chars=settings.profile_max_name_chars,
                      placeholder="A first name or a nickname")

        left, right = st.columns(2)
        with left:
            level_label = st.radio("Knowledge level", [o[0] for o in LEVEL_OPTIONS], key="profile_level_input",
                                   horizontal=True)
            st.caption(next(d for label, _, d in LEVEL_OPTIONS if label == level_label))
        with right:
            risk_label = st.radio("Risk tolerance", [o[0] for o in RISK_OPTIONS], key="profile_risk_input",
                                  horizontal=True)
            if risk_label:
                st.caption(next(d for label, _, d in RISK_OPTIONS if label == risk_label))
            else:
                st.caption("Choose how you feel about ups and downs in what you invest.")

    with st.container(border=True):
        st.markdown("#### :material/flag: Your goals")
        st.caption(f"One row per goal: a name, a target amount and a time horizon in years. "
                   f"Up to {settings.profile_max_goals}. A best guess is fine: you can change it any time, "
                   "or talk a goal through on the **Chat** tab once your profile is saved.")
        edited = st.data_editor(
            st.session_state.get("profile_goals_frame", _goals_frame([])),
            key=f"profile_goals_editor_{st.session_state.get('profile_editor_version', 0)}",
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Goal", max_chars=settings.profile_max_name_chars),
                "target": st.column_config.NumberColumn("Target ($)", min_value=0.0, step=1, format="dollar"),
                "years": st.column_config.NumberColumn("Time horizon (years)", min_value=0.0,
                                                       max_value=float(settings.goals_max_years), format="%.1f"),
            },
        )

    if st.button("Save changes" if saved else "Save profile", type="primary", icon=":material/check:",
                 key="profile_save"):
        rows = edited.astype(object).where(edited.notna(), None).to_dict("records")
        try:
            new_profile = build_profile(
                name=st.session_state.get("profile_name_input"),
                level=next((v for label, v, _ in LEVEL_OPTIONS if label == level_label), None),
                risk=next((v for label, v, _ in RISK_OPTIONS if label == risk_label), None),
                rows=rows, settings=settings,
            )
        except ProfileError as err:
            st.session_state.profile_errors = err.problems
        else:
            # A fresh editor, or its edits would be applied twice.
            st.session_state.profile_goals_frame = _goals_frame(new_profile["goals"])
            st.session_state.profile_editor_version = st.session_state.get("profile_editor_version", 0) + 1
            _save(new_profile, sample=False)
            st.rerun()   # draw the tab bar again, now unlocked

    errors = st.session_state.get("profile_errors")
    if errors:
        st.error("**Your profile can't be saved yet:**\n" + "\n".join(f"- {e}" for e in errors), icon=":material/error:")

    if saved:
        st.divider()
        _render_reset_control("profile_reset")

    st.caption(NOT_ADVICE_NOTE)
    render_disclaimer(GENERAL_DISCLAIMER)


def _render_reset_control(key: str, width: str = "content") -> None:
    """A Reset profile button that asks first. ``key`` names its widgets and its own confirm
    flag, so the Profile tab's and the sidebar's copies ask where they were clicked."""
    confirm = f"{key}_confirm"
    if not st.session_state.get(confirm):
        st.button("Reset profile", icon=":material/restart_alt:", key=key, width=width,
                  on_click=lambda: st.session_state.update({confirm: True}),
                  help="Start a new session: clears your profile, the chat, a loaded portfolio and goal inputs.")
        return
    st.warning("Reset your profile? This clears the chat, any loaded portfolio and your goal inputs, "
               "and locks the app until you save a new profile.", icon=":material/warning:")
    yes, no = st.columns(2)
    with yes:
        st.button("Yes, reset", type="primary", key=f"{key}_yes", on_click=reset_session, width="stretch")
    with no:
        st.button("Cancel", key=f"{key}_no", width="stretch",
                  on_click=lambda: st.session_state.update({confirm: False}))


def render_sidebar_summary() -> None:
    """The sidebar's "About you": a summary of the saved profile, or a pointer to the Profile tab."""
    st.markdown("##### :material/person: About you")
    st.space("xsmall")   # room between the heading and the text under it
    profile = st.session_state.get("profile") or {}
    if is_saved():
        st.markdown(f"**{md_escape(profile.get('name') or '')}**")
        st.caption(profile_summary(profile))
        st.caption("Change it on the **Profile** tab.")
        _render_reset_control("profile_sidebar_reset", width="stretch")
    else:
        st.caption("Set up your profile on the **Profile** tab to start.")
    st.caption(NOT_ADVICE_NOTE)
