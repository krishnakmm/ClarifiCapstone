"""Completing a rough goal in chat, and saving it to the profile. No LLM, no network."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from src.agents import goal_intake as gi
from src.agents import goals as goals_mod
from src.agents.goals import QUESTIONS, GoalParams, GoalsAgent
from src.core.config import get_settings
from src.web_app import profile_tab as pr
from src.web_app.components import GOALS_TAB, TABS_KEY
from src.workflow.router import keyword_route
from src.workflow.workflow import OUT_OF_SCOPE_ANSWER, build_graph, run_turn

EMERGENCY = {"name": "Emergency fund", "target": 10000.0, "years": 2.0}
PROFILE = {"name": "Sam", "knowledge_level": "beginner", "risk_tolerance": "balanced", "source": "profile",
           "goals": [EMERGENCY]}


def talk(*messages, profile=PROFILE):
    """Each message's turn, in one conversation."""
    graph = build_graph()
    return [run_turn(graph, m, thread_id="t", profile=copy.deepcopy(profile)) for m in messages]


def data(turn):
    return turn["results"][0]["data"]


def test_unusable_savings_figures_are_left_out_of_the_goal():
    goal, notes = {"monthly_saving": 400.0}, []
    goals_mod._apply_figures(goal, GoalParams(current_savings=-5, monthly_saving=0), "", None, notes)
    assert goal == {}   # a monthly saving of 0 clears the earlier one
    assert notes == ["Current savings can't be negative, so I left them out."]


# --------------------------------------------------------------------------- goals deleted or changed in the profile

CAR = {"name": "Car", "target": 20000.0, "years": 3.0}


def talk_with(*turns):
    """Like ``talk``, with the profile's goals at the time of each message: (message, goals)."""
    graph = build_graph()
    return [run_turn(graph, m, thread_id="t", profile={**PROFILE, "goals": copy.deepcopy(goals)}) for m, goals in turns]


def test_chat_stops_using_a_goal_deleted_from_the_profile():
    before, after = talk_with(("How much should I save for my car goal?", [EMERGENCY, CAR]),
                              ("How much should I save for my car goal?", [EMERGENCY]))
    assert data(before)["target"] == 20000
    assert "target" not in data(after) and "20,000" not in after["answer"]   # it asks, as for any new goal


def test_chat_uses_a_goals_new_numbers_after_the_profile_changes():
    _, after = talk_with(("How much should I save for my car goal?", [EMERGENCY, CAR]),
                         ("How much should I save for my car goal?", [EMERGENCY, {**CAR, "target": 30000.0}]))
    assert data(after)["target"] == 30000


def test_a_reply_to_a_deleted_goals_question_isnt_taken_as_an_answer():
    _, after = talk_with(("How much should I save for my car goal?", [EMERGENCY, CAR]), ("$5,000", [EMERGENCY]))
    assert "20,000" not in after["answer"]


def test_chat_keeps_its_goal_when_it_was_just_saved_or_another_goal_changes():
    house = {"name": "House", "target": 40000.0, "years": 6.0}
    _, saved, other_gone = talk_with(("I want $40,000 for a house in 6 years", [EMERGENCY, CAR]),
                                     ("make it $50,000", [EMERGENCY, CAR, house]),        # just saved from Chat
                                     ("make it 5 years", [EMERGENCY, house]))             # the car goal was deleted
    assert (data(saved)["target"], data(saved)["years"]) == (50000, 6)
    assert (data(other_gone)["target"], data(other_gone)["years"]) == (50000, 5)


# --------------------------------------------------------------------------- understanding a message


@pytest.mark.parametrize("text, kind", [
    ("I want to retire comfortably", "retirement"), ("saving for a down payment", "home"),
    ("a rainy-day fund", "emergency"), ("my kid's college", "education"), ("a new truck", "car"),
    ("a trip to see houses", "trip"),            # the first one mentioned
    ("I want $50,000", None), ("a scary carpet", None),
])
def test_detect_kind(text, kind):
    assert gi.detect_kind(text) == kind


@pytest.mark.parametrize("text, kind, asked, amount", [
    ("$2,400 a month", "emergency", True, 2400), ("2.5k per month", "retirement", True, 2500),
    ("I spend $2,400/month", "emergency", False, 2400),
    ("$2,400 a month", "emergency", False, None),                            # doesn't say what it is
    ("save $500 a month for retirement", "retirement", True, None),         # put in, not needed
    ("I want to save 3 months, I spend $2,400 a month", "emergency", False, 2400),
    ("$2,400 a month", "home", True, None), ("$2,400", "emergency", True, None),
])
def test_monthly_spending(text, kind, asked, amount):
    assert gi.monthly_spending(text, kind, asked) == amount


@pytest.mark.parametrize("text, price", [
    ("a $300,000 home", 300000), ("a $300k starter home", 300000), ("a house that costs about $450,000", 450000),
    ("a $40,000 house", None), ("a $150,000 house down payment", None), ("$120,000 for a house", None),
])
def test_home_price(text, price):
    assert gi.home_price(text, "home") == price
    assert gi.home_price(text, "car") is None


@pytest.mark.parametrize("amount, text, kind, basis", [
    (2400, "2400", "emergency", "monthly"), (10000, "$10,000", "emergency", None),
    (2400, "$2,400 in total", "emergency", None), (3000, "3000", "retirement", "monthly"),
    (500000, "$500,000", "retirement", None), (350000, "350000", "home", "price"), (40000, "$40,000", "home", None),
    (120000, "save $120,000", "home", None), (2400, "2400", "car", None), (2400, "2400", None, None),
])
def test_read_reply(amount, text, kind, basis):
    assert gi.read_reply(amount, text, kind) == basis


def test_estimates_follow_the_articles_and_say_how():
    for kind, amount, target, says in (("emergency", 2400, 7200, "3 months"), ("retirement", 2000, 600000, "4% rule"),
                                       ("home", 300000, 69000, "20% down payment")):
        result, how = gi.estimate_target(kind, amount)
        assert result == pytest.approx(target) and says in how and f"${target:,.0f}" in how


@pytest.mark.parametrize("text, answers", [
    ("no", True), ("Not yet.", True), ("$2,000", True), ("about 500", True), ("two thousand", True), ("not sure", True),
    ("What's the weather like?", False), ("What happened in 1929?", False), ("thanks", False), ("November", False),
])
def test_answers_savings_question(text, answers):
    assert gi.answers_savings_question(text) is answers


def test_goal_names_are_short_and_plain():
    assert gi.goal_name("trip to Japan", "trip", 40) == "Trip to Japan"
    assert gi.goal_name("x" * 41, "trip", 40) == "Trip"
    assert gi.goal_name("<b>hi</b>", None, 40) == "Savings goal"


# --------------------------------------------------------------------------- the conversation


def test_retirement_from_monthly_spending():
    ask, unsure, years, plan, none = talk("I want to retire comfortably someday", "I'm not sure", "$2,000 a month",
                                          "25 years", "no")
    assert ask["answer"] == gi.KINDS["retirement"].ask and unsure["answer"] == gi.KINDS["retirement"].unsure
    assert "**$600,000**" in years["answer"] and years["answer"].endswith(gi.ASK_YEARS_RETIREMENT)
    assert data(plan)["target"] == 600000 and plan["answer"].endswith(gi.ASK_SAVINGS)
    assert data(plan)["goal_offer"] == {"name": "Retirement", "target": 600000, "years": 25, "current_savings": 0,
                                        "annual_return": None}
    assert none["answer"].startswith("That's fine") and gi.ASK_SAVINGS not in none["answer"]


def test_a_house_goal_ignores_the_only_profile_goal_and_uses_a_plain_savings_reply():
    ask, _, years, plan, again, other = talk("I want to save for a house", "I don't know", "a $300,000 home", "6", "$5,000",
                                             "What's the weather like?")
    assert ask["answer"] == gi.KINDS["home"].ask and "$69,000" in years["answer"]
    assert data(plan)["current_savings"] == 0
    assert (data(again)["target"], data(again)["current_savings"]) == (69000, 5000)      # savings, not a new target
    assert data(again)["monthly_contribution"] < data(plan)["monthly_contribution"]
    assert other["answer"] == OUT_OF_SCOPE_ANSWER


def test_the_savings_question_is_optional_and_asked_once():
    plan, other, later = talk("I want $40,000 for a house in 6 years", "Who won the game?", "make it $50,000 in 7 years for the house")
    assert plan["answer"].endswith(gi.ASK_SAVINGS) and other["answer"] == OUT_OF_SCOPE_ANSWER
    assert data(later)["target"] == 50000 and gi.ASK_SAVINGS not in later["answer"]
    stated = talk("I want $40,000 for a house in 6 years, and I have $5,000 saved")[0]
    assert gi.ASK_SAVINGS not in stated["answer"]


def test_a_new_target_can_answer_the_savings_question():
    changed = talk("I want $40,000 for a house in 6 years", "make it $60,000")[1]
    assert (data(changed)["target"], data(changed)["current_savings"]) == (60000, 0)
    corrected = talk("I want to save for a house", "a $300,000 home", "6 years", "save $300,000")[3]
    assert data(corrected)["target"] == 300000


def test_a_finished_goal_can_still_be_changed():
    graph_turns = talk("I want $40,000 for a house in 6 years", "$5,000", "make it $50,000")
    assert (data(graph_turns[2])["target"], data(graph_turns[2])["current_savings"]) == (50000, 5000)
    assert "worked out the goal this changes" in graph_turns[2]["trace"]["reason"]


def test_another_goal_starts_fresh_but_a_change_keeps_what_was_said():
    first = "I want $40,000 for a house in 6 years, and I have $5,000 saved"
    for new in ("I want a car for $15,000 in 3 years", "I want to save $15,000 in 3 years"):
        turn = talk(first, new)[1]
        assert (data(turn)["target"], data(turn)["current_savings"]) == (15000, 0), new
    changed = talk(first, "make it $50,000 in 7 years")[1]
    assert (data(changed)["target"], data(changed)["current_savings"]) == (50000, 5000)
    named = talk(first, "How is my emergency fund goal going?")[1]
    assert data(named)["target"] == 10000 and data(named)["goal_offer"]["name"] == "Emergency fund"


def test_an_aside_in_an_answer_does_not_start_another_goal():
    turn = talk("I want $40,000 for a house in 6 years", "$5,000 from selling my car")[1]
    assert (data(turn)["target"], data(turn)["current_savings"]) == (40000, 5000)
    essentials = talk("Help me with a new goal for emergencies", "$2,400 a month including the house and car")[1]
    assert "$7,200" in essentials["answer"]


def test_unsure_with_no_kind_of_goal_asks_what_it_is_for():
    ask, unsure, trip, _, _ = talk("Help me set a new goal", "not sure how much", "a trip to Japan", "$3,000", "18 months")
    assert ask["answer"].startswith(QUESTIONS["target"]) and unsure["answer"].startswith(gi.UNSURE_ANY)
    assert trip["answer"] == gi.KINDS["trip"].ask
    assert talk("I want to save $9,000", "no idea")[1]["answer"] == gi.UNSURE_YEARS


def test_llm_amounts_are_put_in_the_right_field(monkeypatch):
    """An LLM that calls a home's price the target, and makes up a name, is corrected by code."""
    parsed = GoalParams(target=300000, home_price=300000, years=6, name="Dream castle")
    llm = SimpleNamespace(with_structured_output=lambda *a, **k: SimpleNamespace(
        invoke=lambda messages: {"raw": None, "parsed": parsed, "parsing_error": None}))
    monkeypatch.setattr(goals_mod, "get_llm", lambda temperature=None, **kw: llm)
    result = GoalsAgent()({"user_query": "I'd like a $300,000 house in 6 years"})["agent_results"][0]
    assert result["data"]["target"] == 69000 and result["data"]["goal_offer"]["name"] == "House"


@pytest.mark.parametrize("query, kind, parsed, target", [
    ("maybe three thousand a month", "retirement", GoalParams(monthly_spending=3000), 900000),
    ("like four grand", "trip", GoalParams(current_savings=4000), 4000),             # a reply filed as savings
])
def test_llm_replies_in_words(monkeypatch, query, kind, parsed, target):
    llm = SimpleNamespace(with_structured_output=lambda *a, **k: SimpleNamespace(
        invoke=lambda messages: {"raw": None, "parsed": parsed, "parsing_error": None}))
    monkeypatch.setattr(goals_mod, "get_llm", lambda temperature=None, **kw: llm)
    out = GoalsAgent()({"user_query": query, "goal": {"kind": kind, "asked": "target"}, "pending_agent": "goals"})
    assert out["goal"]["target"] == target and "current_savings" not in out["goal"]


def test_router_sends_goal_openers_to_goals():
    for q in ("I'm planning for retirement", "I want to buy a home", "How do I pay for college?"):
        assert keyword_route(q).agents == ["goals"], q


# --------------------------------------------------------------------------- saving to the profile


def test_goal_offer_action_and_with_goal():
    s = get_settings()
    house = {"name": "House", "target": 40000.0, "years": 6.0, "current_savings": 5000.0}
    assert pr.goal_offer_action(PROFILE, house, s) == "add"
    saved = pr.with_goal(PROFILE, house, s)
    assert saved["goals"] == [EMERGENCY, {"name": "House", "target": 40000, "years": 6}] and len(PROFILE["goals"]) == 1
    assert pr.goal_offer_action(saved, house, s) is None
    bigger = {**house, "name": "house", "target": 50000.0}
    assert pr.goal_offer_action(saved, bigger, s) == "update"
    assert pr.with_goal(saved, bigger, s)["goals"][1] == {"name": "House", "target": 50000, "years": 6}
    full = {**PROFILE, "goals": [{**EMERGENCY, "name": f"G{i}"} for i in range(s.profile_max_goals)]}
    assert pr.goal_offer_action(full, house, s) == "full"
    with pytest.raises(pr.ProfileError):
        pr.with_goal(full, house, s)
    assert pr.with_goal(PROFILE, {**house, "years": 1 / 12}, s)["goals"][1]["years"] == 0.08


def app(profile=PROFILE):
    at = AppTest.from_file("../src/web_app/app.py", default_timeout=20)
    at.session_state["profile"] = copy.deepcopy(profile)
    at.session_state["profile_saved"] = True
    return at.run()


def shown(at, text):
    return any(text in m.value for m in at.markdown)


def test_yes_saves_the_goal_and_opens_it_on_the_goals_tab():
    at = app()
    at.chat_input[0].set_value("I want $40,000 for a house in 6 years").run()
    assert shown(at, r"Save **House**, \$40,000 in 6 years, to your profile?")
    assert len(at.session_state["profile"]["goals"]) == 1                     # nothing saved without a yes
    at.button(key="goal_offer_yes").click().run()
    assert not at.exception
    assert at.session_state["profile"]["goals"][1] == {"name": "House", "target": 40000, "years": 6}
    assert at.selectbox(key="goals_profile_pick").value == "House"
    assert at.slider(key="goals_target").value == 40000 and at.slider(key="goals_years").value == 6
    assert shown(at, r"Saved **House**, \$40,000 in 6 years") and "goal_offer" not in at.session_state
    assert list(at.session_state["profile_goals_frame"]["name"]) == ["Emergency fund", "House"]

    at.chat_input[0].set_value("$5,000").run()                                # savings given after saving
    assert at.slider(key="goals_savings").value == 5000 and "goal_offer" not in at.session_state
    at.chat_input[0].set_value("make it $50,000").run()
    assert shown(at, "already has a goal with this name")
    at.button(key="goal_offer_yes").click().run()
    assert at.session_state["profile"]["goals"][1]["target"] == 50000 and len(at.session_state["profile"]["goals"]) == 2
    at.button(key="tab_link_saved_goal").click().run()
    assert at.session_state[TABS_KEY] == GOALS_TAB


def test_no_is_remembered_until_a_new_conversation():
    at = app()
    for _ in range(2):
        at.chat_input[0].set_value("I want $40,000 for a house in 6 years").run()
        if [b for b in at.button if b.key == "goal_offer_no"]:
            at.button(key="goal_offer_no").click().run()
    assert "goal_offer" not in at.session_state and len(at.session_state["profile"]["goals"]) == 1
    next(b for b in at.sidebar.button if b.label == "New conversation").click().run()
    at.chat_input[0].set_value("I want $40,000 for a house in 6 years").run()
    assert at.session_state["goal_offer"]["action"] == "add"


def test_a_full_profile_says_so():
    at = app({**PROFILE, "goals": [{**EMERGENCY, "name": f"G{i}"} for i in range(5)]})
    at.chat_input[0].set_value("I want $40,000 for a house in 6 years").run()
    assert shown(at, "already has 5 goals") and not [b for b in at.button if b.key == "goal_offer_yes"]


def test_a_large_target_and_a_stated_return_reach_the_sliders():
    at = app()
    at.chat_input[0].set_value("I want to retire with $900,000 in 25 years at 6%").run()
    at.button(key="goal_offer_yes").click().run()
    assert not at.exception
    assert at.slider(key="goals_target").value == 900000 and at.slider(key="goals_target").max == 1800000
    assert at.slider(key="goals_return_pct").value == 6.0


# --------------------------------------------------------------------------- leaving the Goals tab

TWO_GOALS = {**PROFILE, "goals": [{**EMERGENCY, "years": 1.5}, {"name": "House", "target": 40000.0, "years": 6.0}]}


def open_tab(at, label):
    at.session_state[TABS_KEY] = next(t.label for t in at.tabs if t.label.endswith(label))
    return at.run()


def asked(at):
    return bool([b for b in at.button if b.key == "goal_change_yes"])


def test_leaving_without_a_change_does_not_ask():
    at = open_tab(open_tab(app(TWO_GOALS), "Goals"), "Markets")       # 1.5 years shows as 2: not a change
    assert not at.exception and not asked(at)
    open_tab(at, "Goals")
    at.slider(key="goals_savings").set_value(3000).run()              # not kept in the profile
    assert not asked(open_tab(at, "Chat"))


def test_yes_updates_only_what_changed():
    at = open_tab(app(TWO_GOALS), "Goals")
    at.slider(key="goals_target").set_value(12000).run()
    assert not asked(at)                                              # never while adjusting
    open_tab(at, "Profile")
    assert asked(at) and shown(at, r"Target: \$10,000 → **\$12,000**") and not shown(at, "Timeline:")
    assert at.session_state["profile"]["goals"][0]["target"] == 10000
    at.button(key="goal_change_yes").click().run()
    assert not at.exception and not asked(at)
    assert at.session_state["profile"]["goals"][0] == {"name": "Emergency fund", "target": 12000, "years": 1.5}
    assert list(at.session_state["profile_goals_frame"]["target"]) == [12000, 40000]
    assert not asked(open_tab(open_tab(at, "Goals"), "Chat"))


def test_no_keeps_the_profile_and_asks_again_only_after_another_change():
    at = open_tab(app(TWO_GOALS), "Goals")
    at.slider(key="goals_years").set_value(4).run()
    open_tab(at, "Chat")
    at.button(key="goal_change_no").click().run()
    assert at.session_state["profile"]["goals"] == TWO_GOALS["goals"] and not asked(at)
    open_tab(at, "Goals")
    assert at.slider(key="goals_years").value == 4
    assert not asked(open_tab(at, "Chat"))
    open_tab(at, "Goals")
    at.slider(key="goals_years").set_value(5).run()
    assert asked(open_tab(at, "Chat"))


def test_picking_another_goal_asks_about_the_first():
    at = open_tab(app(TWO_GOALS), "Goals")
    at.slider(key="goals_target").set_value(12000).run()
    at.selectbox(key="goals_profile_pick").select("House").run()
    assert asked(at) and shown(at, "You changed **Emergency fund**")
    at.button(key="goal_change_yes").click().run()
    assert not at.exception
    assert [g["target"] for g in at.session_state["profile"]["goals"]] == [12000, 40000]
    assert at.slider(key="goals_target").value == 40000 and at.selectbox(key="goals_profile_pick").value == "House"


# --------------------------------------------------------------------------- "what if I only save $400 a month?"


def test_a_monthly_saving_reports_the_shortfall_and_keeps_the_rest_of_the_goal():
    turns = talk("I want $40,000 for a house in 6 years, and I have $5,000 saved", "what if I only save $300 a month?",
                 "what about 8 years?")
    first, what_if, longer = (data(t) for t in turns)
    assert turns[1]["agents"] == ["goals"]
    assert (what_if["target"], what_if["years"], what_if["current_savings"]) == (40000, 6, 5000)   # the rest is kept
    w = what_if["what_if"]
    assert w["monthly"] == 300 and 0 < w["shortfall"] < 40000 and w["months_needed"] > 72
    assert f"**${w['shortfall']:,.0f} short** of $40,000" in turns[1]["answer"] and "would take about" in turns[1]["answer"]
    assert first["what_if"] is None
    assert longer["years"] == 8 and longer["what_if"]["monthly"] == 300   # still part of the goal


def test_a_monthly_saving_that_is_enough_says_so_and_rules_find_it():
    turn = talk("I want $10,000 in 2 years", "what if I save $1,000 a month?")[1]
    assert "would be enough" in turn["answer"] and data(turn)["what_if"]["shortfall"] == 0
    assert goals_mod.extract_goal_params("I can put aside $250 per month").monthly_saving == 250
    assert goals_mod.extract_goal_params("I spend $3,000 a month").monthly_saving is None


def test_what_if_text_when_the_saving_never_gets_there():
    text = goals_mod.what_if_text({"monthly": 10, "projected": 1300, "shortfall": 98700, "months_needed": None},
                                  100000, 10, 50)
    assert "wouldn't get there within 50 years" in text
