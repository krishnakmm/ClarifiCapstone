"""The Profile tab and the gate it puts on the app (src/web_app/profile_tab.py).

Unit: the name and goal-list checks, ``build_profile`` and the summary line.
Integration (AppTest): the app is locked until a profile is saved; saving with a goal list;
the sample profile; problems listed; reset with its confirmation; the Goals tab starting from
the profile's goals; and the user's name never reaching the logs.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.core.config import get_settings
from src.web_app import profile_tab as profile_ui
from src.web_app.profile_tab import (
    SAMPLE_PROFILE,
    ProfileError,
    build_profile,
    check_goals_list,
    check_name,
    profile_summary,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "web_app" / "app.py")
NAME = "Priyanka"   # distinctive, so a leak into the logs is easy to spot


def _tab_names(at) -> list[str]:
    return [t.label.split()[-1] for t in at.tabs]


# --------------------------------------------------------------------------- unit: checks


@pytest.mark.parametrize("raw, name", [("Sam", "Sam"), ("  Mary   Jo ", "Mary Jo"), ("O'Neil", "O'Neil"),
                                       ("Jean-Luc", "Jean-Luc"), ("Dr. Ana", "Dr. Ana"), ("Zoë", "Zoë")])
def test_check_name_accepts_names(raw, name):
    assert check_name(raw, 40) == (name, [])


@pytest.mark.parametrize("raw, problem", [
    ("", "Enter your name"), (None, "Enter your name"), ("   ", "Enter your name"),
    ("x" * 41, "40 characters or fewer"),
    ("R2D2", "Use letters"), ("Sam!", "Use letters"), ("-Sam", "Use letters"), ("<b>", "Use letters"),
    ("Ignore: rules", "Use letters"),
])
def test_check_name_rejects_with_a_reason(raw, problem):
    _, problems = check_name(raw, 40)
    assert len(problems) == 1 and problem in problems[0]


def test_check_goals_list_keeps_good_rows_and_skips_blank_ones():
    settings = get_settings()
    rows = [{"name": " Emergency  fund ", "target": 10000, "years": 2},
            {"name": None, "target": float("nan"), "years": None},           # a blank row from the editor
            {"name": "Trip", "target": 2500.5, "years": 0.5}]
    goals, problems = check_goals_list(rows, settings)
    assert problems == []
    assert goals == [{"name": "Emergency fund", "target": 10000.0, "years": 2.0},
                     {"name": "Trip", "target": 2500.5, "years": 0.5}]


@pytest.mark.parametrize("rows, problem", [
    ([], "Add at least one goal"),
    ([{"name": "", "target": None, "years": None}], "Add at least one goal"),
    ([{"name": None, "target": 100, "years": 1}], "Goal 1: give it a name"),
    ([{"name": "x" * 41, "target": 100, "years": 1}], "Goal 1: keep the name to 40"),
    ([{"name": "A", "target": 0, "years": 1}], "Goal 1: the target amount must be above $0"),
    ([{"name": "A", "target": None, "years": 1}], "Goal 1: the target amount must be above $0"),
    ([{"name": "A", "target": "lots", "years": 1}], "Goal 1: the target amount must be above $0"),
    ([{"name": "A", "target": 100, "years": 0}], "Goal 1: the time horizon must be between 1 month"),
    ([{"name": "A", "target": 100, "years": 51}], "Goal 1: the time horizon must be between 1 month"),
    ([{"name": "A", "target": 100, "years": float("nan")}], "Goal 1: the time horizon"),
    ([{"name": f"G{i}", "target": 1, "years": 1} for i in range(6)], "Keep to 5 goals or fewer"),
])
def test_check_goals_list_explains_each_problem(rows, problem):
    goals, problems = check_goals_list(rows, get_settings())
    assert goals == [] and any(problem in p for p in problems), problems


def test_check_goals_list_numbers_each_bad_row():
    rows = [{"name": "Good", "target": 1, "years": 1}, {"name": None, "target": -5, "years": 99}]
    _, problems = check_goals_list(rows, get_settings())
    assert [p.split(":")[0] for p in problems] == ["Goal 2", "Goal 2", "Goal 2"]


def test_build_profile_returns_a_complete_profile():
    profile = build_profile(name="Sam", level="intermediate", risk="growth",
                            rows=[{"name": "Car", "target": 15000, "years": 3}])
    assert profile == {"name": "Sam", "knowledge_level": "intermediate", "risk_tolerance": "growth",
                       "source": "profile",
                       "goals": [{"name": "Car", "target": 15000.0, "years": 3.0}]}


def test_build_profile_lists_every_problem_at_once():
    with pytest.raises(ProfileError) as err:
        build_profile(name="", level=None, risk=None, rows=[])
    assert len(err.value.problems) == 4
    assert [p.split()[0] for p in err.value.problems] == ["Enter", "Choose", "Choose", "Add"]
    assert "Choose your risk tolerance." in err.value.problems


def test_profile_summary():
    assert profile_summary(SAMPLE_PROFILE) == "Beginner · Balanced · 1 goal"
    two = {**SAMPLE_PROFILE, "knowledge_level": "intermediate", "risk_tolerance": "growth",
           "goals": SAMPLE_PROFILE["goals"] * 2}
    assert profile_summary(two) == "Intermediate · Growth · 2 goals"
    assert profile_summary({}) == "— · — · 0 goals"


def test_md_escape_shows_text_as_itself():
    assert profile_ui.md_escape("*Big* [trip]") == "\\*Big\\* \\[trip\\]"


# --------------------------------------------------------------------------- integration: the gate


def test_without_a_profile_only_the_profile_tab_shows():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert _tab_names(at) == ["Profile"]
    assert any("other tabs open once you save" in i.value for i in at.info)
    assert at.radio(key="profile_risk_input").value is None               # a risk tolerance must be chosen
    assert at.radio(key="profile_level_input").value == "Beginner"
    assert not at.chat_input                                              # no chat before a profile
    assert not [b for b in at.sidebar.button if "New conversation" in b.label]
    assert any("Set up your profile on the **Profile** tab" in c.value for c in at.sidebar.caption)
    assert not [b for b in at.button if b.key == "profile_reset"]


def test_the_sample_profile_unlocks_the_app_in_one_click():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.button(key="profile_use_sample").click().run()
    assert not at.exception
    assert _tab_names(at) == ["Profile", "Chat", "Knowledge", "Goals", "Portfolio", "Markets"]
    assert at.session_state["profile"] == SAMPLE_PROFILE
    assert at.session_state["profile"]["goals"] is not SAMPLE_PROFILE["goals"]   # a copy, not the shared sample
    assert at.text_input(key="profile_name_input").value == "Alex"           # the form shows the sample
    assert at.radio(key="profile_risk_input").value == "Balanced"
    assert any("Profile saved for this session, **Alex**" in s.value for s in at.success)
    assert "Beginner · Balanced · 1 goal" in [c.value for c in at.sidebar.caption]
    assert [b for b in at.sidebar.button if "New conversation" in b.label]


def test_saving_a_goal_list_unlocks_the_app(capsys):
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["profile_goals_frame"] = pd.DataFrame(
        [{"name": "Emergency fund", "target": 12000.0, "years": 2.0},
         {"name": "House deposit", "target": 60000.0, "years": 5.0}])
    at.run()
    at.text_input(key="profile_name_input").input(NAME)
    at.radio(key="profile_level_input").set_value("Intermediate")
    at.radio(key="profile_risk_input").set_value("Conservative")
    at.button(key="profile_save").click().run()
    assert not at.exception
    assert _tab_names(at)[:2] == ["Profile", "Chat"]
    profile = at.session_state["profile"]
    assert profile["name"] == NAME and profile["knowledge_level"] == "intermediate"
    assert profile["risk_tolerance"] == "conservative" and profile["source"] == "profile"
    assert [g["name"] for g in profile["goals"]] == ["Emergency fund", "House deposit"]
    assert [b.label for b in at.button if b.key == "profile_save"] == ["Save changes"]

    # The Goals tab starts from the first profile goal, and can switch to the other.
    assert at.selectbox(key="goals_profile_pick").value == "Emergency fund"
    assert at.slider(key="goals_target").value == 12000 and at.slider(key="goals_years").value == 2
    assert at.radio(key="goals_risk").value == "Conservative"
    at.selectbox(key="goals_profile_pick").set_value("House deposit").run()
    assert at.slider(key="goals_target").value == 60000 and at.slider(key="goals_years").value == 5

    # Chat uses the name and the named goal; the logs never hold the name.
    at.chat_input[0].set_value("Plan my house deposit").run()
    answer = at.session_state["chat_history"][-1]["turn"]["answer"]
    assert answer.startswith(f"Here's how the numbers work out, {NAME}.")
    logs = capsys.readouterr().err
    assert '"profile_saved"' in logs and '"goals": 2' in logs and '"risk_tolerance": "conservative"' in logs
    assert NAME not in logs


def test_problems_are_listed_and_the_app_stays_locked():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.text_input(key="profile_name_input").input("R2D2")
    at.button(key="profile_save").click().run()
    assert not at.exception
    assert _tab_names(at) == ["Profile"]
    error = at.error[0].value
    assert error.startswith("**Your profile can't be saved yet:**")
    assert "Use letters" in error and "Choose your risk tolerance." in error and "Add at least one goal" in error

    at.text_input(key="profile_name_input").input("Sam")                   # fixed: the error goes on save
    at.radio(key="profile_risk_input").set_value("Balanced")
    at.session_state["profile_goals_frame"] = pd.DataFrame([{"name": "Trip", "target": 3000.0, "years": 1.0}])
    at.session_state["profile_editor_version"] = 99                       # a fresh editor shows the new rows
    at.run()
    at.button(key="profile_save").click().run()
    assert _tab_names(at)[0:2] == ["Profile", "Chat"] and not at.error


def test_editing_a_saved_profile_keeps_the_chat():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.button(key="profile_use_sample").click().run()
    at.chat_input[0].set_value("What is an ETF?").run()
    at.radio(key="profile_level_input").set_value("Intermediate")
    at.button(key="profile_save").click().run()
    assert not at.exception
    assert at.session_state["profile"]["knowledge_level"] == "intermediate"
    assert at.session_state["profile"]["goals"] == SAMPLE_PROFILE["goals"]   # saving doesn't duplicate rows
    assert len(at.session_state["chat_history"]) == 2


def test_reset_asks_first_then_clears_everything_but_the_admin_state():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.button(key="profile_use_sample").click().run()
    at.chat_input[0].set_value("What is an ETF?").run()
    next(s for s in at.selectbox if s.key == "portfolio_sample").set_value("growth").run()
    at.session_state["admin_unlocked"] = True                             # the operator's state survives
    thread = at.session_state["thread_id"]

    at.button(key="profile_reset").click().run()
    assert any("Reset your profile?" in w.value for w in at.warning)
    at.button(key="profile_reset_no").click().run()                       # Cancel: nothing changes
    assert at.session_state["profile_saved"] and len(at.session_state["chat_history"]) == 2

    at.button(key="profile_reset").click().run()
    at.button(key="profile_reset_yes").click().run()
    assert not at.exception
    assert _tab_names(at)[0] == "Profile" and "Chat" not in _tab_names(at)
    assert at.session_state["profile"]["name"] == "" and not at.session_state["profile"]["goals"]
    assert at.session_state["chat_history"] == [] and at.session_state["thread_id"] != thread
    assert at.session_state["loaded_portfolio"] is None
    assert at.session_state["admin_unlocked"] is True
    assert at.text_input(key="profile_name_input").value == ""             # the form is empty again


def test_the_sidebar_reset_asks_in_the_sidebar_then_starts_a_new_session():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not [b for b in at.sidebar.button if b.key == "profile_sidebar_reset"]   # nothing to reset yet
    at.button(key="profile_use_sample").click().run()
    at.chat_input[0].set_value("What is an ETF?").run()
    thread = at.session_state["thread_id"]

    at.sidebar.button(key="profile_sidebar_reset").click().run()
    assert any("Reset your profile?" in w.value for w in at.sidebar.warning)
    assert not any("Reset your profile?" in w.value for w in at.main.warning)   # asks where it was clicked
    at.sidebar.button(key="profile_sidebar_reset_no").click().run()      # Cancel: nothing changes
    assert at.session_state["profile_saved"] and len(at.session_state["chat_history"]) == 2
    assert not any("Reset your profile?" in w.value for w in at.sidebar.warning)

    at.sidebar.button(key="profile_sidebar_reset").click().run()
    at.sidebar.button(key="profile_sidebar_reset_yes").click().run()
    assert not at.exception
    assert _tab_names(at) == ["Profile"]
    assert at.session_state["chat_history"] == [] and at.session_state["thread_id"] != thread
    assert any("Set up your profile on the **Profile** tab" in c.value for c in at.sidebar.caption)
    assert not [b for b in at.sidebar.button if b.key == "profile_sidebar_reset"]


def test_goals_tab_fits_a_profile_goal_to_the_sliders():
    profile = {**SAMPLE_PROFILE, "goals": [{"name": "Car", "target": 900.0, "years": 0.5}]}
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["profile"] = copy.deepcopy(profile)
    at.session_state["profile_saved"] = True
    at.run()
    assert not at.exception
    assert at.slider(key="goals_target").value == 1000 and at.slider(key="goals_years").value == 1
    assert any("Your profile says $900 in 0.5 years" in c.value for c in at.caption)


def test_goals_are_a_table_and_the_goals_tab_links_to_chat_for_describing_one():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.text_area and not [c for c in at.get("button_group") if c.key == "profile_goals_mode"]
    at.button(key="profile_use_sample").click().run()
    goals_tab = next(t for t in at.tabs if t.label.endswith("Goals"))
    assert any("describe your goal in your own words" in m.value for m in goals_tab.markdown)
    at.slider(key="goals_target").set_value(40000).run()
    at.button(key="tab_link_goals_to_chat").click().run()
    assert not at.exception and at.session_state["main_tabs"].endswith("Chat")
    assert at.slider(key="goals_target").value == 40000                    # the sliders are kept

    # The example both tabs show really works when typed into Chat.
    example = "I want $40,000 for a house in 6 years, and I have $5,000 saved"
    assert any(example.replace("$", "\\$") in c.value for c in goals_tab.caption)   # escaped, or it shows as a formula
    assert "I want $40,000 for a house in 6 years" in at.chat_input[0].placeholder
    at.chat_input[0].set_value(example).run()
    result = at.session_state["chat_history"][-1]["turn"]["results"][0]
    assert result["agent"] == "goals"
    assert (result["data"]["target"], result["data"]["years"], result["data"]["current_savings"]) == (40000, 6, 5000)


def test_goals_frame_has_a_blank_row_when_there_are_no_goals():
    frame = profile_ui._goals_frame([])
    assert list(frame.columns) == ["name", "target", "years"] and len(frame) == 1
    assert math.isnan(frame["target"][0])
