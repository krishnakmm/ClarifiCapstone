"""Streamlit shell UI tests using AppTest."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "web_app" / "app.py")

# A saved profile, so the app's tabs are open. Its one goal matches the Goals tab's defaults.
TEST_PROFILE = {"name": "Sam", "knowledge_level": "beginner", "risk_tolerance": "balanced", "source": "profile",
                "goals": [{"name": "House deposit", "target": 50000.0, "years": 5.0}]}


def _new(timeout: int = 15, profile: dict | None = TEST_PROFILE) -> AppTest:
    """The app, with ``profile`` already saved (None: no profile, so the app is locked)."""
    import copy

    at = AppTest.from_file(APP_PATH, default_timeout=timeout)
    if profile is not None:
        at.session_state["profile"] = copy.deepcopy(profile)
        at.session_state["profile_saved"] = True
    return at


def test_app_loads_without_exceptions_and_renders_six_tabs():
    at = _new()
    at.run()

    assert not at.exception
    labels = [tab.label for tab in at.tabs]
    assert len(labels) == 6
    for expected in ("Profile", "Chat", "Portfolio", "Markets", "Goals", "Knowledge"):
        assert any(expected in label for label in labels), f"missing tab {expected}: {labels}"


def test_tabs_follow_a_beginners_order():
    """Profile first; then: ask, learn, plan, review holdings, then watch markets."""
    at = _new()
    at.run()

    names = [tab.label.split()[-1] for tab in at.tabs]   # drop the leading icon
    assert names == ["Profile", "Chat", "Knowledge", "Goals", "Portfolio", "Markets"]


def test_chat_submission_returns_sample_answer_and_disclaimer():
    at = _new()
    at.run()

    at.chat_input[0].set_value("What is AAPL trading at?").run()

    assert not at.exception
    history = at.session_state["chat_history"]
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    turn = history[1]["turn"]
    assert turn["agents"] == ["market"]
    assert turn["answer"].startswith("**AAPL**: $228.50")   # tests run in mock mode: sample quote
    assert turn["disclaimer"]

    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "sample data: illustrative figures, not a real quote" in markdown_text
    assert "ClariFi provides financial education" in markdown_text


def _asked(at) -> list[str]:
    return [m["content"] for m in at.session_state["chat_history"] if m["role"] == "user"]


def _cut_off(at, question: str, turn: dict | None = None, error: Exception | None = None) -> None:
    """Leave the session as Streamlit does when a click or message stops the run while ``question`` is being answered."""
    import queue
    from concurrent.futures import Future

    from src.web_app import app as app_mod

    asked = {"content": question, "at": "2026-12-29T12:00:00+00:00"}
    future: Future = Future()
    if error:
        future.set_exception(error)
    else:
        future.set_result(turn)
    at.session_state["chat_queue"] = [asked]
    at.session_state["chat_job"] = app_mod.ChatJob(future, queue.SimpleQueue(), queue.SimpleQueue(), app_mod.DraftView(), asked)


def _turn(question: str) -> dict:
    from src.workflow.workflow import build_graph, run_turn

    return run_turn(build_graph(), question, "cut-off")


def test_a_question_cut_off_by_the_next_one_keeps_its_answer():
    at = _new()
    at.run()
    _cut_off(at, "What is a bond?", _turn("What is a bond?"))
    at.chat_input[0].set_value("What is AAPL trading at?").run()

    assert not at.exception and _asked(at) == ["What is a bond?", "What is AAPL trading at?"]
    history = at.session_state["chat_history"]
    assert [m["role"] for m in history] == ["user", "assistant"] * 2
    assert history[1]["turn"]["agents"] == ["finance_qa"] and history[3]["turn"]["agents"] == ["market"]
    assert "chat_job" not in at.session_state and at.session_state["chat_queue"] == []


def test_an_answer_cut_off_by_any_other_click_is_shown_once():
    at = _new()
    at.run()
    _cut_off(at, "What is a bond?", _turn("What is a bond?"))
    at.run()
    at.run()
    assert not at.exception and _asked(at) == ["What is a bond?"] and len(at.session_state["chat_history"]) == 2


def test_waiting_questions_are_answered_in_order():
    at = _new()
    at.run()
    at.session_state["chat_queue"] = [{"content": q, "at": "2026-12-29T12:00:00+00:00"} for q in ("What is an ETF?", "What is a bond?")]
    at.chat_input[0].set_value("What is AAPL trading at?").run()
    assert not at.exception and _asked(at) == ["What is an ETF?", "What is a bond?", "What is AAPL trading at?"]
    assert len(at.session_state["chat_history"]) == 6


def test_a_new_conversation_drops_what_was_being_answered():
    at = _new()
    at.run()
    _cut_off(at, "What is a bond?", _turn("What is a bond?"))
    next(b for b in at.button if b.label == "New conversation").click().run()
    assert not at.exception and at.session_state["chat_history"] == [] and "chat_job" not in at.session_state


def test_an_answer_that_crashed_does_not_block_the_chat():
    at = _new()
    at.run()
    _cut_off(at, "What is a bond?", error=RuntimeError("boom"))
    at.run()
    assert at.exception and "chat_job" not in at.session_state
    at.session_state["chat_queue"] = []
    at.chat_input[0].set_value("What is an ETF?").run()
    assert not at.exception and _asked(at) == ["What is an ETF?"]


def test_example_question_button_and_new_conversation_reset():
    at = _new()
    at.run()

    initial_thread = at.session_state["thread_id"]
    example_btn = next(b for b in at.button if b.key == "example_q_0")
    example_btn.click().run()

    assert not at.exception
    assert len(at.session_state["chat_history"]) == 2
    assert at.session_state["chat_history"][1]["turn"]["agents"] == ["finance_qa"]

    new_conv_btn = next(b for b in at.sidebar.button if "New conversation" in b.label)
    assert new_conv_btn.help == "Clears the chat only. To start over completely, use Reset profile below."
    labels = [b.label for b in at.sidebar.button]
    assert labels.index("New conversation") < labels.index("Reset profile")   # "below" is true
    new_conv_btn.click().run()

    assert not at.exception
    assert at.session_state["chat_history"] == []
    assert at.session_state["thread_id"] != initial_thread


def test_sidebar_about_you_summarizes_the_saved_profile_and_keeps_the_not_advice_note():
    at = _new()
    at.run()

    assert not at.exception
    assert len(at.sidebar.radio) == 0                                  # the settings moved to the Profile tab
    assert any(m.value == "**Sam**" for m in at.sidebar.markdown)
    captions = [c.value for c in at.sidebar.caption]
    assert "Beginner · Balanced · 1 goal" in captions
    assert any("Change it on the **Profile** tab" in c for c in captions)
    note = [c for c in captions if "tailor explanations" in c]
    assert len(note) == 1 and "never to give personal advice" in note[0]
    assert sum("Six specialist coaches" in c for c in captions) == 1 and \
        any("Six specialist coaches" in c and "Tax Education" in c for c in captions)


def test_sidebar_css_never_pulls_text_up_over_a_heading():
    """Regression: a negative caption margin drew "Set up your profile..." over the About you heading."""
    import re

    from src.web_app.components import _STYLE_CSS

    sidebar_rules = [line for line in _STYLE_CSS.splitlines() if 'data-testid="stSidebar"' in line]
    assert sidebar_rules
    assert not [r for r in sidebar_rules if re.search(r"margin[\w-]*:\s*-", r)]


# --------------------------------------------------------------------------- theme and readability

THEME_PATH = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"


def _theme() -> dict:
    import tomllib

    return tomllib.loads(THEME_PATH.read_text(encoding="utf-8"))["theme"]


def _contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two #RRGGBB colours."""
    def lum(h: str) -> float:
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_no_web_app_module_shadows_a_standard_library_module():
    """``streamlit run src/web_app/app.py`` puts ``src/web_app/`` first on ``sys.path``, so a module there named
    like a standard-library one replaces it for every import in the app. ``profile.py`` did: PyTorch's
    ``import cProfile`` then failed and the knowledge-base search model couldn't load."""
    import sys

    web_app = Path(__file__).resolve().parents[1] / "src" / "web_app"
    names = {p.stem for p in web_app.glob("*.py")} | {p.name for p in web_app.iterdir() if p.is_dir()}
    assert not names & set(sys.stdlib_module_names)


def test_theme_file_uses_only_options_this_streamlit_knows():
    from streamlit import config

    known = set(config._config_options_template)

    def paths(table: dict, prefix: str):
        for key, value in table.items():
            if isinstance(value, dict):
                yield from paths(value, f"{prefix}.{key}")
            else:
                yield f"{prefix}.{key}"

    import tomllib

    whole = tomllib.loads(THEME_PATH.read_text(encoding="utf-8"))
    unknown = [p for section, table in whole.items() for p in paths(table, section) if p not in known]
    assert not unknown, f"Streamlit doesn't know these options: {unknown}"


def test_streamlit_config_holds_only_the_look_and_hides_deploy():
    import tomllib

    whole = tomllib.loads(THEME_PATH.read_text(encoding="utf-8"))
    assert set(whole) == {"theme", "client"}                    # UI theme and toolbar only; app settings live in config.yaml
    assert whole["client"] == {"toolbarMode": "minimal"}        # no "Deploy" button or developer menu


def test_banner_starts_near_the_top_of_the_page():
    import re

    from src.web_app.components import _STYLE_CSS

    rule = re.search(r'\[data-testid="stMainBlockContainer"\]\s*\{([^}]*)\}', _STYLE_CSS)
    assert rule and float(re.search(r"padding-top:\s*([\d.]+)rem", rule.group(1)).group(1)) <= 2.5
    assert "stHeader" not in _STYLE_CSS                          # the header stays: it reopens a collapsed sidebar


def test_theme_accent_is_the_brand_teal_in_both_modes():
    from src.web_app.components import BRAND_LOGO_SVG

    theme = _theme()
    assert theme["primaryColor"] == theme["light"]["primaryColor"] == theme["dark"]["primaryColor"] == "#0F766E"
    assert "#0F766E" in BRAND_LOGO_SVG                                  # the logo's own teal


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_theme_colours_are_readable(mode):
    t = _theme()[mode]
    assert _contrast(t["textColor"], t["backgroundColor"]) >= 7                # body text: WCAG AAA
    assert _contrast(t["sidebar"]["textColor"], t["sidebar"]["backgroundColor"]) >= 7
    assert _contrast(t["linkColor"], t["backgroundColor"]) >= 4.5              # links: WCAG AA
    assert _contrast(t["primaryColor"], "#FFFFFF") >= 4.5                      # white text on primary buttons
    assert _contrast(t["primaryColor"], t["backgroundColor"]) >= 3             # controls against the page


def test_captions_and_brand_text_arent_faded():
    import re

    from src.web_app.components import _STYLE_CSS

    caption = re.search(r'\[data-testid="stCaptionContainer"\]\s*\{([^}]*)\}', _STYLE_CSS)
    assert caption and "color: inherit" in caption.group(1)
    assert float(re.search(r"opacity:\s*([\d.]+)", caption.group(1)).group(1)) >= 0.8
    for cls in (".clarifi-hero-sub", ".clarifi-sidebar-brand-tag"):
        rule = re.search(re.escape(cls) + r"\s*\{([^}]*)\}", _STYLE_CSS).group(1)
        assert "opacity" not in rule, cls


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_chat_icons_have_distinct_readable_colours(mode):
    """The question and answer icons were Streamlit's red and orange, too alike: now indigo and teal."""
    from src.web_app.components import _STYLE_CSS, CHAT_ASSISTANT_COLOR, CHAT_USER_COLOR

    assert f'[data-testid="stChatMessageAvatarUser"] {{ background-color: {CHAT_USER_COLOR}' in _STYLE_CSS
    assert f'[data-testid="stChatMessageAvatarAssistant"] {{ background-color: {CHAT_ASSISTANT_COLOR}' in _STYLE_CSS
    page = _theme()[mode]["backgroundColor"]
    for colour in (CHAT_USER_COLOR, CHAT_ASSISTANT_COLOR):
        assert _contrast(colour, "#FFFFFF") >= 4.5, colour             # the white icon on it
        assert _contrast(colour, page) >= 3, colour                     # the icon against the page
    import colorsys

    hue = [colorsys.rgb_to_hls(*(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)))[0] * 360
           for c in (CHAT_USER_COLOR, CHAT_ASSISTANT_COLOR)]
    assert min(abs(hue[0] - hue[1]), 360 - abs(hue[0] - hue[1])) >= 60  # clearly different hues


def test_disclaimer_notes_follow_the_disclaimer_escaped_and_only_when_there_are_some(monkeypatch):
    """The notes about this answer are listed inside the same notice, after the fixed disclaimer."""
    from src.web_app import components

    shown: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **kwargs: shown.append(body))
    components.render_disclaimer("Fixed text.", ["A note <b>here</b>.", "Second note.", "Check $5 and $6."])
    components.render_disclaimer("Fixed text.", [])
    components.render_disclaimer("Fixed text.")
    with_notes, *without = shown
    assert with_notes.index("Fixed text.") < with_notes.index("About this answer") < with_notes.index("Second note.")
    assert "&lt;b&gt;here&lt;/b&gt;" in with_notes and "<b>here" not in with_notes
    assert "Check &#36;5 and &#36;6." in with_notes   # two bare dollar signs would be read as a formula
    assert all("About this answer" not in html and "Fixed text." in html for html in without)


def test_a_chat_answer_shows_its_disclaimer_notes(monkeypatch):
    from src.web_app import components

    seen: list[tuple] = []
    monkeypatch.setattr(components, "render_disclaimer", lambda text, notes=None: seen.append((text, notes)))
    monkeypatch.setattr(components.st, "markdown", lambda *a, **k: None)
    monkeypatch.setattr(components.st, "expander", lambda *a, **k: __import__("contextlib").nullcontext())
    monkeypatch.setattr(components.st, "caption", lambda *a, **k: None)
    components.render_answer({"answer": "x", "disclaimer": "Fixed.", "disclaimer_notes": ["Note."], "agents": [],
                              "citations": [], "results": [], "trace": {}})
    assert seen == [("Fixed.", ["Note."])]


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_chart_colours_stand_out_on_the_page_in_both_modes(mode):
    from src.web_app.app import PORTFOLIO_COLORS
    from src.web_app.components import CHART_PALETTE

    page = _theme()[mode]["backgroundColor"]
    for colour in {*CHART_PALETTE, *PORTFOLIO_COLORS.values()}:
        assert _contrast(colour, page) >= 3, colour                     # WCAG's level for chart graphics


def test_latency_target_label_takes_the_theme_text_colour():
    import pandas as pd

    from src.web_app import metrics

    turns = pd.DataFrame({"time": pd.to_datetime(["2026-12-18 10:00"]), "latency_ms": [1200], "agents": ["goals"]})
    fig = metrics._latency_over_time(turns, 3000)
    (label,) = fig.layout.annotations
    assert label.text == "3 s target" and label.font.color is None    # no fixed grey that vanishes on dark
    assert _contrast(fig.layout.shapes[0].line.color, _theme()["dark"]["backgroundColor"]) >= 3


def test_goals_chart_legend_sits_below_the_plot_not_on_the_title():

    at = _new()
    at.run()                                                         # every tab renders on each run
    chart = next(c for c in at.get("plotly_chart") if "Year-by-year" in c.proto.spec)
    assert json.loads(chart.proto.spec)["layout"]["legend"]["y"] < 0


def test_metric_cards_and_example_chips_are_styled_in_brand_teal():
    import re

    from src.web_app.components import _STYLE_CSS

    metric = re.search(r'\[data-testid="stMetric"\]\s*\{([^}]*)\}', _STYLE_CSS)
    assert metric and "rgba(15, 118, 110" in metric.group(1)          # the logo's teal, translucent
    chip = re.search(r"\.st-key-example_chips button\s*\{([^}]*)\}", _STYLE_CSS)
    assert chip and "border-radius: 999px" in chip.group(1)


def test_example_questions_are_chips_with_a_topic_icon():
    from src.web_app.app import EXAMPLE_ICONS, EXAMPLE_QUESTIONS

    assert {tag for _, tag in EXAMPLE_QUESTIONS} == set(EXAMPLE_ICONS)   # every topic has an icon
    at = _new()
    at.run()
    chips = [b for b in at.button if (b.key or "").startswith("example_q_")]
    assert [b.label for b in chips] == [q for q, _ in EXAMPLE_QUESTIONS]
    assert [b.icon for b in chips] == [EXAMPLE_ICONS[t] for _, t in EXAMPLE_QUESTIONS]


TOPIC_AGENTS = {"Finance Q&A": "finance_qa", "Portfolio": "portfolio", "Markets": "market", "Goals": "goals",
                "News": "news", "Tax": "tax_qa"}


def test_more_questions_cover_every_topic_and_route_to_it_offline():
    from src.web_app.app import EXAMPLE_ICONS, EXAMPLE_QUESTIONS, MORE_QUESTIONS
    from src.workflow.router import keyword_route

    assert list(MORE_QUESTIONS) == list(EXAMPLE_ICONS)                    # every topic, in the chips' order
    chips = {q for q, _ in EXAMPLE_QUESTIONS}
    every = [q for qs in MORE_QUESTIONS.values() for q in qs]
    assert len(every) == len(set(every)) and not chips & set(every)       # no repeats, none already a chip
    for topic, questions in MORE_QUESTIONS.items():
        assert len(questions) >= 4
        for question in questions:                                        # with no LLM, the keyword rules still
            assert TOPIC_AGENTS[topic] in keyword_route(question).agents, question   # reach the topic's agent


def _more_buttons(at):
    return [b for b in at.button if (b.key or "").startswith("more_q_")]


def test_the_more_questions_chip_shows_one_topic_at_a_time():
    from src.web_app.app import EXAMPLE_ICONS, MORE_QUESTIONS

    at = _new()
    at.run()
    topics = at.button_group(key="more_questions_topic")
    assert topics.value == "Finance Q&A"
    assert list(topics.options) == [f"{icon} {t}" for t, icon in EXAMPLE_ICONS.items()]
    assert [b.label for b in _more_buttons(at)] == list(MORE_QUESTIONS["Finance Q&A"])
    topics.set_value("Goals").run()
    labels = [b.label for b in _more_buttons(at)]
    assert labels == [q.replace("$", r"\$") for q in MORE_QUESTIONS["Goals"]]   # $ shown as itself, not maths
    at.button_group(key="more_questions_topic").set_value(None).run()          # topic cleared: the first again
    assert [b.label for b in _more_buttons(at)] == list(MORE_QUESTIONS["Finance Q&A"])


def test_a_more_question_is_asked_as_written_before_and_after_the_first_answer():
    from src.web_app.app import MORE_QUESTIONS

    at = _new()
    at.run()
    at.button_group(key="more_questions_topic").set_value("Goals").run()
    next(b for b in _more_buttons(at) if b.key == "more_q_Goals_1").click().run()
    assert not at.exception
    asked = [m["content"] for m in at.session_state["chat_history"] if m["role"] == "user"]
    assert asked == [MORE_QUESTIONS["Goals"][1]]                               # the $ kept in the question itself
    assert not any(m.value.startswith("**Welcome") for m in at.markdown)

    at.button_group(key="more_questions_topic").set_value("Tax").run()         # the chip stays above the chat
    next(b for b in _more_buttons(at) if b.key == "more_q_Tax_0").click().run()
    assert not at.exception
    asked = [m["content"] for m in at.session_state["chat_history"] if m["role"] == "user"]
    assert asked == [MORE_QUESTIONS["Goals"][1], MORE_QUESTIONS["Tax"][0]]


def test_profile_tab_groups_its_fields_in_two_cards():
    at = _new(profile=None)
    at.run()
    headings = [m.value for m in at.markdown if m.value.startswith("#### ")]
    assert headings == ["#### :material/badge: About you", "#### :material/flag: Your goals"]


def test_sidebar_about_you_has_room_under_its_heading():
    at = _new(profile=None)
    at.run()
    names = [type(e).__name__ for e in at.sidebar]
    heading = next(i for i, e in enumerate(at.sidebar) if getattr(e, "value", "") == "##### :material/person: About you")
    assert names[heading + 1] != "Caption"                            # a spacer before the first caption


def test_the_profile_reaches_chat():
    at = _new(profile={**TEST_PROFILE, "risk_tolerance": "growth", "knowledge_level": "intermediate"})
    at.run()
    assert any(m.value.startswith("**Welcome, Sam.**") for m in at.markdown)

    at.chat_input[0].set_value("Plan my house deposit goal").run()           # no numbers: the profile goal's
    assert not at.exception
    turn = at.session_state["chat_history"][-1]["turn"]
    assert turn["agents"] == ["goals"]
    data = turn["results"][0]["data"]
    assert data["risk_tolerance"] == "growth" and data["target"] == 50000 and data["years"] == 5
    assert turn["answer"].startswith("Here's how the numbers work out, Sam.")
    assert "Using your profile goal **House deposit**." in turn["answer"]


@pytest.mark.parametrize("typed, level, text", [
    ("NOT A TICKER!", "error", "isn't a valid ticker symbol"),
    ("ZZZZ", "warning", "No quote is available for `ZZZZ`"),   # mock mode: not in the sample file
])
def test_markets_tab_reports_bad_lookups_without_inventing_a_quote(typed, level, text):
    at = _new()
    at.run()
    assert any("Look up a ticker" in m.value for m in at.markdown)   # no lookup until the button is pressed
    next(t for t in at.text_input if t.key == "markets_ticker_input").set_value(typed)
    next(b for b in at.button if "Look up" in b.label).click().run()
    assert not at.exception
    result = at.session_state["market_lookup_result"]
    assert "quote" not in result and result["level"] == level
    shown = at.error if level == "error" else at.warning
    assert any(text in m.value for m in shown)


def test_markets_tab_charts_the_trend_for_the_chosen_period():
    at = _new()
    at.run()
    next(b for b in at.button if "Look up" in b.label).click().run()          # AAPL
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Change, 6 months" in labels and "Largest drop" in labels
    result = at.session_state["market_lookup_result"]
    assert len(result["history"]["days"]) == 262
    at.session_state["markets_period"] = "1M"
    at.run()
    assert not at.exception and "Change, 1 month" in [m.label for m in at.metric]
    assert any("Daily closing prices up to 2026-12-11" in c.value for c in at.caption)


def test_markets_tab_shows_a_short_history_whole_and_a_quote_without_one(monkeypatch):
    from src.data import market_api

    def short(symbol):
        return {"symbol": symbol, "days": ["2026-11-30", "2026-12-01", "2026-12-11"], "closes": [10.0, 9.0, 12.0], "fetched_at": None,
                "cache_status": "fallback", "freshness": {"status": "fallback", "as_of": "2026-12-11", "provider": "sample_data"}}

    monkeypatch.setattr(market_api, "get_history", short)
    at = _new()
    at.run()
    look_up = lambda: next(b for b in at.button if "Look up" in b.label).click().run()  # noqa: E731
    look_up()
    assert not at.exception and at.session_state["markets_period"] == "All"
    assert "Change, since 2026-11-30" in [m.label for m in at.metric]

    def none(symbol):
        raise market_api.HistoryUnavailable(symbol, "none")

    monkeypatch.setattr(market_api, "get_history", none)
    look_up()
    assert not at.exception and any("no trend to show" in i.value for i in at.info)
    assert any(m.label == "Price" for m in at.metric)


def test_markets_tab_shows_key_figures_with_unknowns_as_not_available():
    at = _new()
    at.run()
    next(b for b in at.button if "Look up" in b.label).click().run()          # AAPL: every figure in the test file
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["P/E ratio"] == "35.2" and metrics["Dividend yield"] == "0.41%" and metrics["Sector"] == "Technology"
    assert metrics["52-week range"] == "$180.00 to $240.00"
    assert any("81% of the way from the 52-week low" in c.value for c in at.caption)
    next(t for t in at.text_input if t.key == "markets_ticker_input").set_value("SPY")
    next(b for b in at.button if "Look up" in b.label).click().run()          # not in the file: range from the closes
    metrics = {m.label: m.value for m in at.metric}
    assert not at.exception and metrics["P/E ratio"] == "Not available" and metrics["Dividend yield"] == "Not available"
    assert any("uses daily closing prices" in c.value for c in at.caption)


def test_metric_tiles_wrap_long_values_and_key_figures_are_smaller():
    from src.web_app.components import _STYLE_CSS
    from src.web_app.illustrations import ART_CSS

    wrap = next(line for line in _STYLE_CSS.splitlines() if '[data-testid="stMetricValue"] *' in line)
    assert "white-space: normal !important" in wrap                # Streamlit's own rule cuts a long value off with "…"
    assert '.st-key-key_figures [data-testid="stMetricValue"] { font-size: 1.25rem;' in ART_CSS


def _open_markets(at: AppTest) -> AppTest:
    at.session_state["main_tabs"] = ":material/trending_up: Markets"
    return at.run()


def test_the_markets_tab_shows_the_overview_when_it_opens_and_not_before():
    at = _new()
    at.run()
    assert "markets_overview" not in at.session_state            # another tab is open: nothing is looked up
    _open_markets(at)
    assert not at.exception
    overview = at.session_state["markets_overview"]
    assert [h["symbol"] for h in overview["histories"]] == ["SPY", "QQQ", "BND", "VXUS", "IWM"] and not overview["missing"]
    tiles = {m.label: m for m in at.metric}
    spy = overview["histories"][0]["closes"]
    assert tiles["SPY"].value == f"${spy[-1]:,.2f}" and tiles["SPY"].proto.delta_description == "6 months"
    assert 100 < len(tiles["SPY"].proto.chart_data) < 140        # about six months of trading days
    assert any("Follows 500 large U.S. companies" in c.value and f"{(spy[-1] / spy[-2] - 1) * 100:+.2f}% on " in c.value for c in at.caption)
    at.run()
    assert at.session_state["markets_overview"]["at"] == overview["at"]   # a rerun doesn't look it up again


def test_the_markets_overview_is_looked_up_again_once_it_is_old_and_names_a_missing_fund(monkeypatch):
    from src.data import market_api

    def history(symbol, holding=False):
        if symbol == "QQQ":
            raise market_api.HistoryUnavailable(symbol, "no prices")
        return real(symbol, holding=holding)

    at = _open_markets(_new())
    kept = at.session_state["markets_overview"]
    at.session_state["markets_overview"] = {**kept, "at": kept["at"] - 31 * 60}
    real = market_api.get_history
    monkeypatch.setattr(market_api, "get_history", history)
    at.run()
    assert not at.exception and at.session_state["markets_overview"]["at"] > kept["at"] - 31 * 60
    assert any("No prices are available right now for QQQ" in w.value for w in at.warning)
    assert "QQQ" not in {m.label for m in at.metric}


@pytest.mark.parametrize("typed, says", [("AAPL", "two or three different tickers (you entered 1)"),
                                         ("AAPL MSFT SPY QQQ", "you entered 4"), ("AAPL, !!", "Not valid ticker symbols: !!")])
def test_markets_comparison_needs_two_or_three_valid_tickers(typed, says):
    at = _new()
    at.run()
    at.text_input(key="markets_compare_input").set_value(typed)
    at.button(key="markets_compare_button").click().run()
    assert not at.exception and any(says in w.value for w in at.warning)


def test_markets_comparison_rebases_each_ticker_to_100():
    at = _new()
    at.run()
    at.text_input(key="markets_compare_input").set_value("aapl, MSFT ZZZZ")
    at.button(key="markets_compare_button").click().run()
    assert not at.exception and any("for ZZZZ" in w.value for w in at.warning)   # no history: left out
    labels = [m.label for m in at.metric]
    assert "AAPL, 6 months" in labels and "MSFT, 6 months" in labels
    at.session_state["markets_compare_period"] = "1M"
    at.run()
    assert not at.exception and "AAPL, 1 month" in [m.label for m in at.metric]


def test_compare_symbols_parses_typed_tickers():
    from src.web_app.app import compare_symbols
    assert compare_symbols(" aapl, msft;AAPL  $spy ") == (["AAPL", "MSFT", "SPY"], [])
    assert compare_symbols("AAPL, way-too-long-symbol") == (["AAPL"], ["way-too-long-symbol"])


def test_markets_note_links_to_chat_which_answers_its_example():
    at = _new()
    at.run()
    markets = next(t for t in at.tabs if t.label.endswith("Markets"))
    assert any("How is the market doing today?" in m.value for m in markets.markdown)
    at.button(key="tab_link_markets_to_chat").click().run()
    assert not at.exception and at.session_state["main_tabs"].endswith("Chat")
    at.chat_input[0].set_value("How is the market doing today?").run()
    turn = at.session_state["chat_history"][-1]["turn"]
    assert turn["agents"] == ["market"] and "**SPY**" in turn["answer"] and not at.exception


def test_other_tabs_interactions_run_without_error():
    at = _new()
    at.run()

    # Portfolio: choosing a sample loads it
    next(s for s in at.selectbox if s.key == "portfolio_sample").set_value("growth").run()
    assert not at.exception
    assert at.session_state["loaded_portfolio"]["name"] == "Growth"

    # Markets lookup
    markets_input = next(t for t in at.text_input if t.key == "markets_ticker_input")
    markets_input.set_value("MSFT")
    lookup_btn = next(b for b in at.button if "Look up" in b.label)
    lookup_btn.click().run()
    assert not at.exception
    assert at.session_state["market_lookup_symbol"] == "MSFT"
    quote = at.session_state["market_lookup_result"]["quote"]
    assert quote["symbol"] == "MSFT" and quote["freshness"]["provider"] == "sample_data"
    assert any("Trading day 2026-12-11" in c.value and "not a real quote" in c.value for c in at.caption)

    # Knowledge filter: its list is drawn only while its tab is open
    at.session_state["main_tabs"] = ":material/menu_book: Knowledge"
    kb_input = next(t for t in at.text_input if t.key == "knowledge_search_input")
    kb_input.set_value("Roth").run()
    assert not at.exception
    assert any(b.label == "Roth vs. Traditional IRA" for b in at.button)


# --------------------------------------------------------------------------- local times in freshness badges


def test_format_local_time_converts_to_the_given_zone():
    from zoneinfo import ZoneInfo

    from src.web_app.components import format_local_time

    utc = "2026-12-15T23:41:05+00:00"
    assert format_local_time(utc, ZoneInfo("America/New_York")) == "2026-12-15 18:41 EST"
    assert format_local_time(utc, ZoneInfo("Asia/Kolkata")) == "2026-12-16 05:11 IST"
    assert format_local_time("2026-12-15T23:41:05", ZoneInfo("America/New_York")) == "2026-12-15 18:41 EST"  # no zone: UTC
    assert format_local_time("2026-12-11", ZoneInfo("UTC")) == "2026-12-11 00:00 UTC"
    assert format_local_time("not a time") == "not a time" and format_local_time(None) == ""


@pytest.mark.parametrize("name, expected", [("America/Chicago", "America/Chicago"), (None, None),
                                            ("", None), ("Not/AZone", None)])
def test_user_timezone_comes_from_the_browser(monkeypatch, name, expected):
    from types import SimpleNamespace

    from src.web_app import components

    monkeypatch.setattr(components, "st", SimpleNamespace(context=SimpleNamespace(timezone=name)))
    tz = components.user_timezone()
    assert (str(tz) if tz else None) == expected


def test_chat_badge_uses_the_fetch_time_of_the_quote_it_reports():
    from src.web_app.components import _fetched_at

    live = {"status": "live", "as_of": "2026-12-15", "provider": "alpha_vantage"}
    stale = {"status": "fallback", "as_of": "2026-12-14", "provider": "alpha_vantage"}
    result = {"freshness": stale, "data": {"quotes": [
        {"freshness": live, "fetched_at": "2026-12-15T23:00:00+00:00"},
        {"freshness": stale, "fetched_at": "2026-12-14T15:00:00+00:00"},
    ]}}
    assert _fetched_at(result) == "2026-12-14T15:00:00+00:00"
    assert _fetched_at({"freshness": live, "data": {}}) is None


def test_markets_badge_shows_fetch_time_locally_and_sample_data_its_date(monkeypatch):
    from datetime import datetime

    from src.data import market_api

    fetched = "2026-12-15T23:41:05+00:00"
    live_quote = {"symbol": "MSFT", "price": 480.0, "change": 2.0, "change_pct": 0.42, "volume": 10,
                  "trading_day": "2026-12-15", "fetched_at": fetched, "cache_status": "miss",
                  "freshness": {"status": "live", "as_of": "2026-12-15", "provider": "alpha_vantage"}}
    with monkeypatch.context() as patch:   # undone on exit; conftest's own patches stay
        patch.setattr(market_api, "get_quote", lambda sym: live_quote)
        at = _new()
        at.run()
        next(t for t in at.text_input if t.key == "markets_ticker_input").set_value("MSFT")
        next(b for b in at.button if "Look up" in b.label).click().run()
    assert not at.exception
    # AppTest has no browser, so the server's local zone is used.
    local = datetime.fromisoformat(fetched).astimezone().strftime("%Y-%m-%d %H:%M")
    badges = [m.value for m in at.markdown if "clarifi-badge" in m.value and "alpha_vantage" in m.value]
    assert badges and f"as of {local}" in badges[0]

    # Back to the offline file: in tests, the fixed made-up one (mock mode)
    at = _new()
    at.run()
    next(t for t in at.text_input if t.key == "markets_ticker_input").set_value("AAPL")
    next(b for b in at.button if "Look up" in b.label).click().run()
    badges = [m.value for m in at.markdown if "clarifi-badge" in m.value and "sample_data" in m.value]
    assert badges and "as of 2026-12-11<" in badges[0]   # a date only: sample data has no fetch time


def test_news_badge_uses_the_result_fetch_time_locally():
    from datetime import datetime

    from src.web_app.components import _fetched_at, format_local_time

    fetched = "2026-12-15T23:41:05+00:00"
    result = {"freshness": {"status": "cached", "as_of": fetched, "provider": "tavily"},
              "data": {"items": [], "fetched_at": fetched}}
    assert _fetched_at(result) == fetched
    assert format_local_time(fetched) == datetime.fromisoformat(fetched).astimezone().strftime("%Y-%m-%d %H:%M %Z")


# --------------------------------------------------------------------------- a click while the page is loading


def test_inputs_filled_from_the_profile_are_sent_again_unless_the_user_is_on_their_tab():
    """Otherwise a click while the page loads leaves the Goals sliders at their minimum, and the next one saves that
    as the goal."""
    from src.web_app.app import GOALS_TAB
    from src.web_app.components import CHAT_TAB
    resent = lambda: [s.proto.set_value for s in at.slider if s.key.startswith("goals_")]   # noqa: E731
    at = _new()
    for tab in (CHAT_TAB, CHAT_TAB, GOALS_TAB):          # loading, another click, then opening Goals
        at.session_state["main_tabs"] = tab
        at.run()
        assert not at.exception and len(resent()) == 4 and all(resent()), tab
        assert at.text_input(key="profile_name_input").proto.set_value
    at.run()
    assert not any(resent())                              # staying on Goals: a slider being moved is left alone

    at.session_state["run_finished"] = False              # as a click during the run leaves it
    at.run()
    assert all(resent()) and at.session_state["run_finished"] is True
    assert at.slider(key="goals_target").value == 50000 and at.slider(key="goals_years").value == 5

    at.slider(key="goals_target").set_value(80000).run()  # a real change is kept, and still asked about on leaving
    at.session_state["main_tabs"] = CHAT_TAB
    at.run()
    assert at.slider(key="goals_target").value == 80000 and at.session_state["goals_change_ask"]["target"] == 80000


# --------------------------------------------------------------------------- chat: newest first, local times


def test_chat_exchanges_are_newest_first_with_each_question_above_its_answer():
    from src.web_app.app import chat_exchanges

    u1, a1, u2, a2, u3 = ({"role": r, "n": n} for r, n in
                          [("user", 1), ("assistant", 1), ("user", 2), ("assistant", 2), ("user", 3)])
    assert chat_exchanges([u1, a1, u2, a2, u3]) == [[u3], [u2, a2], [u1, a1]]
    assert chat_exchanges([a1, u2, a2]) == [[u2, a2], [a1]]          # a stray answer keeps its own place
    assert chat_exchanges([]) == []


def test_chat_shows_newest_exchange_first_with_local_times():
    from datetime import datetime

    at = _new()
    at.run()
    at.chat_input[0].set_value("What is an ETF?").run()
    at.chat_input[0].set_value("Any market news today?").run()
    assert not at.exception

    history = at.session_state["chat_history"]
    assert [h["role"] for h in history] == ["user", "assistant", "user", "assistant"]   # stored oldest first
    for h in history:
        assert datetime.fromisoformat(h["at"]).utcoffset().total_seconds() == 0           # stored in UTC

    messages = at.chat_message
    assert [m.name for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[0].markdown[0].value == "Any market news today?"                       # newest question on top
    assert messages[2].markdown[0].value == "What is an ETF?"
    assert history[3]["turn"]["agents"] == ["news"]
    # AppTest has no browser, so the server's local zone is used.
    for msg, item in zip(messages, [history[2], history[3], history[0], history[1]]):
        local = datetime.fromisoformat(item["at"]).astimezone().strftime("%Y-%m-%d %H:%M")
        assert local in msg.caption[0].value


def test_messages_without_a_time_still_render():
    at = _new()
    at.run()
    at.chat_input[0].set_value("What is an ETF?").run()
    for item in at.session_state["chat_history"]:
        item.pop("at")                                   # as stored before timestamps existed
    at.run()
    assert not at.exception
    assert all(not any("schedule" in c.value for c in m.caption) for m in at.chat_message)


# --------------------------------------------------------------------------- Goals tab and chat


def _metric(at, label):
    return next(m for m in at.metric if m.label == label).value


def test_goals_tab_uses_the_calculator_and_the_risk_default():
    at = _new()
    at.run()
    assert not at.exception
    assert at.radio(key="goals_risk").value == "Balanced"            # no profile risk yet: balanced
    assert at.slider(key="goals_return_pct").value == 5.0
    at.slider(key="goals_savings").set_value(5000).run()
    assert _metric(at, "Monthly saving needed") == "$640.87"          # the plan's known-good value
    assert any("Default for balanced: 5% a year." == c.value for c in at.caption)
    assert not any("Sample interactive calculator" in c.value for c in at.caption)   # no longer a sample

    at.radio(key="goals_risk").set_value("Conservative").run()       # a new risk level brings its default back
    assert at.slider(key="goals_return_pct").value == 3.0
    assert _metric(at, "Monthly saving needed") != "$640.87"

    at.slider(key="goals_return_pct").set_value(6.5).run()           # the slider overrides the default
    assert any("You're using your own assumption, 6.5%." in c.value for c in at.caption)
    assert at.slider(key="goals_return_pct").max == 12.0


def test_goals_tab_says_it_covers_saving_and_not_loans():
    goals_tab = next(t for t in _new().run().tabs if t.label.endswith("Goals"))
    note = next(c.value for c in goals_tab.caption if "loans" in c.value)
    assert "saving toward something by a certain date" in note and "already saved" in note
    assert "doesn't cover loans" in note


def test_goals_tab_starts_from_the_profile_risk_and_warns_on_short_timelines():
    at2 = _new(profile={**TEST_PROFILE, "risk_tolerance": "growth"})
    at2.run()
    assert at2.radio(key="goals_risk").value == "Growth" and at2.slider(key="goals_return_pct").value == 7.0
    at2.slider(key="goals_years").set_value(2).run()
    assert any("short timeline calls for caution" in w.value for w in at2.warning)
    at2.slider(key="goals_savings").set_value(100000).run()
    assert _metric(at2, "Monthly saving needed") == "$0.00"
    assert any("could reach the target on their own" in s.value for s in at2.success)


def test_chat_and_goals_tab_give_the_same_number():
    at = _new()                                                       # balanced profile
    at.run()
    at.chat_input[0].set_value("I want $50,000 in 5 years and I have $5,000 saved").run()
    data = at.session_state["chat_history"][-1]["turn"]["results"][0]["data"]
    at.slider(key="goals_savings").set_value(5000).run()             # same inputs on the tab
    assert _metric(at, "Monthly saving needed") == f"${data['monthly_contribution']:,.2f}" == "$640.87"


def test_a_risk_stated_in_chat_asks_before_changing_the_profile():
    at = _new(profile={**TEST_PROFILE, "risk_tolerance": "growth"})
    at.run()
    at.chat_input[0].set_value("I want $50,000 in 5 years").run()
    assert "profile_change_offer" not in at.session_state              # nothing stated, nothing offered
    at.chat_input[0].set_value("I'm pretty cautious with money. Redo my goal.").run()
    assert not at.exception
    assert at.session_state["profile"]["risk_tolerance"] == "growth"   # not changed yet
    assert at.session_state["profile_change_offer"] == {"risk_tolerance": "conservative"}
    assert any("Update your profile from **growth** to **conservative**?" in m.value for m in at.markdown)
    assert len(at.session_state["chat_history"]) == 4

    at.button(key="profile_offer_no").click().run()                     # No: the profile stays
    assert at.session_state["profile"]["risk_tolerance"] == "growth"
    assert "profile_change_offer" not in at.session_state

    at.chat_input[0].set_value("I'm pretty cautious with money. Redo my goal.").run()
    at.button(key="profile_offer_yes").click().run()                    # Yes: the profile, sidebar and Goals tab follow
    assert not at.exception
    assert at.session_state["profile"]["risk_tolerance"] == "conservative"
    assert at.session_state["profile"]["source"] == "chat" and at.session_state["profile"]["name"] == "Sam"
    assert "Beginner · Conservative · 1 goal" in [c.value for c in at.sidebar.caption]
    assert at.radio(key="goals_risk").value == "Conservative"
    assert at.radio(key="profile_risk_input").value == "Conservative"
    assert len(at.session_state["chat_history"]) == 6                # accepting didn't repeat a question


# --------------------------------------------------------------------------- Portfolio tab


def _portfolio_app():
    at = _new(20)
    at.run()
    assert not at.exception
    return at


def _choose_sample(at, stem):
    next(s for s in at.selectbox if s.key == "portfolio_sample").set_value(stem).run()
    assert not at.exception


def test_portfolio_tab_starts_with_nothing_loaded_and_offers_three_ways_in():
    at = _portfolio_app()
    assert at.session_state["loaded_portfolio"] is None                   # no silent default
    assert any("No portfolio loaded yet" in m.value for m in at.markdown)
    assert list(at.segmented_control(key="portfolio_mode").options) == ["Sample", "Enter manually", "Upload a file"]
    sample = next(s for s in at.selectbox if s.key == "portfolio_sample")
    assert sample.value is None and len(sample.options) == 21
    assert "Diversification score" not in {m.label for m in at.metric}    # nothing to analyze yet
    assert "Analysis" not in {e.label for e in at.expander}


def test_loading_a_sample_shows_its_mix_and_analysis_at_once():
    at = _portfolio_app()
    _choose_sample(at, "big_tech_concentrated")
    loaded = at.session_state["loaded_portfolio"]
    assert loaded["name"] == "Big Tech Concentrated" and loaded["source"] == "sample"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total value"] == "$81,575" and metrics["Holdings"] == "6"
    assert any("illustrative prices" in c.value for c in at.caption)
    assert not any(b.label == "Analyze" for b in at.button)               # no button to press
    assert metrics["Diversification score"] == "41 / 100" and metrics["Risk profile"] == "Growth"
    assert metrics["Top sector: Technology"] == "57%" and metrics["Weighted expense ratio"] == "No funds"
    text = "\n".join(m.value for m in at.markdown)
    assert "Technology is 57% of your stock holdings" in text
    assert "ClariFi provides financial education" in text                 # disclaimer on the tab


def test_a_loaded_portfolio_shows_its_collapsible_sections_in_order():
    at = _portfolio_app()
    _choose_sample(at, "big_tech_concentrated")
    tab = next(t for t in at.tabs if "Portfolio" in t.label)
    loaders, *rest = tab.expander
    assert loaders.label == "Choose or change a portfolio" and not loaders.proto.expanded   # folded away once loaded
    sections = [e for e in rest if e.label != "See the percentages"]     # that one is inside the risk section, closed
    assert [s.label for s in sections] == ["Metrics", "Analysis", "Risk and comparison", "Portfolio holdings", "Market update"]
    assert [s.proto.expanded for s in sections] == [True, True, True, False, False]   # the figures first
    metrics, analysis, _risk, holdings, _update = sections

    table = holdings.dataframe[0].value
    assert len(table) == 6 and list(table["Value ($)"]) == sorted(table["Value ($)"], reverse=True)
    assert [m.label for m in metrics.metric] == ["Total value", "Holdings", "Largest holding"]
    assert len(metrics.get("plotly_chart")) == 3
    assert "Diversification score" in [m.label for m in analysis.metric]
    assert any("Technology is 57% of your stock holdings" in m.value for m in analysis.markdown)


def test_the_analysis_follows_the_loaded_portfolio():
    at = _portfolio_app()
    _choose_sample(at, "growth")
    assert {m.label: m.value for m in at.metric}["Risk profile"] == "Growth"
    _choose_sample(at, "bond_bunker")
    assert at.session_state["loaded_portfolio"]["name"] == "Bond Bunker"
    assert {m.label: m.value for m in at.metric}["Risk profile"] == "Conservative"
    next(b for b in at.button if b.key == "portfolio_clear").click().run()
    assert not at.exception
    assert "Risk profile" not in {m.label for m in at.metric}             # gone with the portfolio


def test_chat_and_goals_use_only_a_portfolio_the_user_loaded():
    at = _portfolio_app()
    at.chat_input[0].set_value("How diversified is my portfolio?").run()
    assert at.session_state["chat_history"][1]["turn"]["answer"].startswith("There's no portfolio loaded yet")
    at.chat_input[0].set_value("I want $50,000 in 5 years").run()
    assert "(from your profile)" in at.session_state["chat_history"][3]["turn"]["answer"]

    _choose_sample(at, "bond_bunker")
    at.chat_input[0].set_value("I want $60,000 in 5 years").run()
    # The saved profile's risk tolerance comes before a loaded portfolio's.
    assert "(from your profile)" in at.session_state["chat_history"][5]["turn"]["answer"]
    at.chat_input[0].set_value("How diversified is my portfolio?").run()
    assert "**Bond Bunker**" in at.session_state["chat_history"][7]["turn"]["answer"]

    next(b for b in at.button if b.key == "portfolio_clear").click().run()
    assert at.session_state["loaded_portfolio"] is None


def test_manual_entry_loads_valid_rows_and_reports_bad_ones():
    import pandas as pd

    at = _new(20)
    at.session_state["portfolio_manual_frame"] = pd.DataFrame([
        {"ticker": "vti", "quantity": 10.0, "price": 300.0, "asset_class": "us_equity", "asset_type": "fund",
         "sector": None, "name": None, "expense_ratio_pct": 0.03},
        {"ticker": None, "quantity": None, "price": None, "asset_class": None, "asset_type": None,
         "sector": None, "name": None, "expense_ratio_pct": None},              # an empty row is ignored
    ])
    at.run()
    at.segmented_control(key="portfolio_mode").set_value("Enter manually").run()
    next(b for b in at.button if b.key == "portfolio_use_manual").click().run()
    assert not at.exception
    loaded = at.session_state["loaded_portfolio"]
    assert loaded["source"] == "manual" and loaded["holdings"][0]["ticker"] == "VTI" and loaded["holdings"][0]["value"] == 3000
    assert any("Entered by hand" in c.value for c in at.caption)

    at.session_state["portfolio_manual_frame"] = pd.DataFrame([
        {"ticker": "VTI", "quantity": 1.0, "price": None, "asset_class": "us_equity", "asset_type": "fund",
         "sector": None, "name": None, "expense_ratio_pct": None}])
    at.session_state["portfolio_editor_version"] = 7                    # a fresh editor shows the new rows
    at.run()
    next(b for b in at.button if b.key == "portfolio_use_manual").click().run()
    assert any("row 1, column `price`: is empty" in e.value for e in at.error)
    assert at.session_state["loaded_portfolio"]["holdings"][0]["value"] == 3000   # the old one stays loaded


def test_manual_entry_can_start_from_the_loaded_portfolio():
    at = _portfolio_app()
    _choose_sample(at, "three_fund_classic")
    at.segmented_control(key="portfolio_mode").set_value("Enter manually").run()
    next(b for b in at.button if "Start from the loaded portfolio" in b.label).click().run()
    assert not at.exception
    frame = at.session_state["portfolio_manual_frame"]
    assert list(frame["ticker"]) == ["VTI", "VXUS", "BND"]


def test_upload_mode_offers_the_template_and_sample_downloads():
    from src.agents import portfolio as pf
    from src.web_app import app as app_mod

    at = _portfolio_app()
    at.segmented_control(key="portfolio_mode").set_value("Upload a file").run()
    assert not at.exception
    download = next(s for s in at.selectbox if s.key == "portfolio_download_sample")
    assert download.value == "all_eggs_one_basket"                       # the first sample when none is chosen
    # the template is itself a valid portfolio, so a downloaded template uploads cleanly
    template = pf.parse_portfolio(pf.TEMPLATE_CSV.encode(), "clarifi_portfolio_template.csv")
    assert [h["ticker"] for h in template["holdings"]] == ["VTI", "AAPL", "VMFXX"]
    assert app_mod.PORTFOLIO_MODES[-1] == "Upload a file"


class _Upload:
    def __init__(self, name, data):
        self.name, self._data = name, data

    def getvalue(self):
        return self._data


def test_upload_callback_loads_a_good_file_and_lists_problems_for_a_bad_one(monkeypatch):
    from src.web_app import app as app_mod

    state: dict = {}
    monkeypatch.setattr(app_mod.st, "session_state", _State(state))
    state["portfolio_upload"] = _Upload("mine.csv", b"ticker,quantity,price,asset_class,asset_type\nBND,2,74,bond,fund\n")
    app_mod._load_upload()
    assert state["loaded_portfolio"]["name"] == "mine" and state["loaded_portfolio"]["source"] == "upload"
    assert "portfolio_errors" not in state

    state["portfolio_upload"] = _Upload("bad.csv", b"ticker,quantity,price,asset_class,asset_type\nBND,-2,74,bond,fund\n")
    app_mod._load_upload()
    assert state["portfolio_errors"]["items"] == ["row 2, column `quantity`: must be above 0"]
    assert state["loaded_portfolio"]["name"] == "mine"                   # a bad file doesn't replace a good one

    state["portfolio_upload"] = None                                    # the file was removed
    app_mod._load_upload()
    assert state["loaded_portfolio"]["name"] == "mine"


class _State(dict):
    """A dict with attribute access, standing in for st.session_state."""

    def __init__(self, backing):
        super().__init__()
        object.__setattr__(self, "_b", backing)

    def __getattr__(self, key):
        try:
            return self._b[key]
        except KeyError:
            raise AttributeError(key) from None

    def __setattr__(self, key, value):
        self._b[key] = value

    def get(self, key, default=None):
        return self._b.get(key, default)

    def pop(self, key, default=None):
        return self._b.pop(key, default)


def test_accepting_with_no_offer_waiting_changes_nothing(monkeypatch):
    """A second click on "Yes" after the offer is gone."""
    from src.web_app import app as app_mod

    state: dict = {"profile": dict(TEST_PROFILE)}
    monkeypatch.setattr(app_mod.st, "session_state", _State(state))
    app_mod._accept_profile_change()
    assert state == {"profile": TEST_PROFILE}


def test_sector_chart_frame_groups_broad_funds_and_skips_non_equity():
    from src.web_app.app import sector_chart_frame

    holdings = [
        {"value": 60, "asset_class": "us_equity", "sector": "Technology"},
        {"value": 40, "asset_class": "us_equity", "sector": ""},
        {"value": 100, "asset_class": "bond", "sector": ""},
    ]
    frame = sector_chart_frame(holdings)
    assert list(frame["sector"]) == ["Broad funds (no single sector)", "Technology"]   # smallest first, for a horizontal bar
    assert list(frame["pct"]) == [40, 60]
    assert sector_chart_frame([{"value": 5, "asset_class": "cash", "sector": ""}]).empty


def _sector_chart(sample):
    from src.agents import portfolio as pf
    from src.web_app.app import sector_chart

    portfolio = pf.load_sample(sample)
    fig = sector_chart(portfolio["holdings"], pf.analyze_portfolio(portfolio))
    return fig, dict(zip(fig.data[0].y, fig.data[0].marker.color, strict=True))


def test_sector_chart_gives_broad_funds_no_warning():
    """The balanced sample is 76% broad funds, which isn't one sector: a grey bar, below where the line starts."""
    from src.web_app.app import BROAD_FUNDS, FLAGGED_COLOR, NEUTRAL_COLOR

    fig, colours = _sector_chart("balanced")
    assert colours[BROAD_FUNDS] == NEUTRAL_COLOR and FLAGGED_COLOR not in colours.values()
    assert fig.data[0].y[0] == BROAD_FUNDS                               # always the bottom bar
    assert fig.layout.shapes[0].y0 == 0.5                                # bar 0 spans -0.5 to 0.5


def test_sector_chart_marks_only_the_flagged_sector():
    from src.web_app.app import FLAGGED_COLOR

    fig, colours = _sector_chart("big_tech_concentrated")
    assert [s for s, c in colours.items() if c == FLAGGED_COLOR] == ["Technology"]
    assert fig.layout.shapes[0].y0 == -0.5                               # no broad funds: the line spans every bar


def test_sector_chart_of_broad_funds_alone_has_no_flag_line():
    from src.agents import portfolio as pf
    from src.web_app.app import sector_chart

    portfolio = pf.load_sample("balanced")
    funds = [h for h in portfolio["holdings"] if not h["sector"]]
    fig = sector_chart(funds, pf.analyze_portfolio({**portfolio, "holdings": funds}))
    assert len(fig.data[0].y) == 1 and not fig.layout.shapes and not fig.layout.annotations


def test_portfolio_categories_have_their_own_colours():
    from src.web_app.app import PORTFOLIO_COLORS

    assert len(set(PORTFOLIO_COLORS.values())) == len(PORTFOLIO_COLORS)


def test_a_portfolio_with_no_stocks_says_there_is_no_sector_mix():
    import pandas as pd

    at = _new(20)
    at.session_state["portfolio_manual_frame"] = pd.DataFrame([
        {"ticker": "BND", "quantity": 10.0, "price": 74.0, "asset_class": "bond", "asset_type": "fund",
         "sector": None, "name": None, "expense_ratio_pct": 0.03}])
    at.run()
    at.segmented_control(key="portfolio_mode").set_value("Enter manually").run()
    next(b for b in at.button if b.key == "portfolio_use_manual").click().run()
    assert any("no sector mix" in i.value for i in at.info)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Top sector"] == "—" and metrics["Weighted expense ratio"] == "0.03%"


# --------------------------------------------------------------------------- the Goals tab's analysis


class _GoalLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        self.calls += 1
        return AIMessage(content="**How you get there:** you put money in and growth helps.")


def _goals_tab(at):
    return next(t for t in at.tabs if t.label.endswith("Goals"))


def test_the_llm_is_called_only_when_the_user_asks_for_the_analysis(monkeypatch):
    from src.agents import goals as goals_mod
    llm = _GoalLLM()
    monkeypatch.setattr(goals_mod, "get_llm", lambda *a, **k: llm)
    at = _new(20)
    at.run()
    at.slider(key="goals_target").set_value(40000).run()
    at.slider(key="goals_years").set_value(6).run()
    at.slider(key="goals_savings").set_value(5000).run()
    assert at.button(key="goals_analyze").label == "Explain my plan"
    assert llm.calls == 0 and not at.button(key="goals_analyze").disabled         # adjusting costs nothing
    assert any("Adjust the goal until it looks right" in c.value for c in _goals_tab(at).caption)

    at.button(key="goals_analyze").click().run()
    assert not at.exception and llm.calls == 1
    assert at.button(key="goals_analyze").disabled                                 # nothing new to analyze
    assert any("you put money in" in m.value for m in _goals_tab(at).markdown)
    table = _goals_tab(at).table[0].value
    assert "Take 1 more year (7 years)" in list(table.index) and len(table) == 4

    at.slider(key="goals_years").set_value(7).run()                                # a change: ready again
    assert not at.button(key="goals_analyze").disabled and llm.calls == 1
    assert not any("you put money in" in m.value for m in _goals_tab(at).markdown)  # no stale explanation
    assert any("changed the goal since" in c.value for c in _goals_tab(at).caption)

    at.slider(key="goals_years").set_value(6).run()                                # back again: kept, no new call
    assert at.button(key="goals_analyze").disabled and llm.calls == 1
    assert any("you put money in" in m.value for m in _goals_tab(at).markdown)


def test_each_part_of_the_goal_makes_it_ready_to_analyze_again(monkeypatch):
    from src.agents import goals as goals_mod
    monkeypatch.setattr(goals_mod, "get_llm", lambda *a, **k: _GoalLLM())
    at = _new(20)
    at.run()
    for change in (lambda: at.slider(key="goals_target").set_value(60000), lambda: at.slider(key="goals_savings").set_value(1000),
                   lambda: at.slider(key="goals_return_pct").set_value(6.0), lambda: at.radio(key="goals_risk").set_value("Growth")):
        at.button(key="goals_analyze").click().run()
        assert at.button(key="goals_analyze").disabled
        change().run()
        assert not at.button(key="goals_analyze").disabled


def test_without_an_llm_the_standard_analysis_shows_and_can_be_retried():
    at = _new(20)
    at.run()
    at.button(key="goals_analyze").click().run()
    assert not at.exception
    text = "\n".join(m.value for m in _goals_tab(at).markdown)
    assert "standard one" in text and "What matters most" in text
    assert "$" not in text.replace("\\$", "")                                      # escaped, or it shows as a formula
    assert not at.button(key="goals_analyze").disabled


def test_only_recent_analyses_are_kept(monkeypatch):
    from src.agents import goals as goals_mod
    monkeypatch.setattr(goals_mod, "get_llm", lambda *a, **k: _GoalLLM())
    at = _new(20)
    at.run()
    at.session_state["goals_analyses"] = {(str(i),): {"data": {}, "content": ""} for i in range(10)}
    at.button(key="goals_analyze").click().run()
    kept = list(at.session_state["goals_analyses"])
    assert len(kept) == 10 and ("0",) not in kept and kept[-1][1] == 50000.0


# --------------------------------------------------------------------------- Goals tab: examples, scenarios, today's money


def _goal_metrics(at):
    return {m.label: m.value for m in at.metric}


def test_a_goal_example_fills_in_editable_values_without_touching_the_profile_goal():
    profile = {**TEST_PROFILE, "goals": [{"name": "House", "target": 40000.0, "years": 6.0}]}
    at = _new(20, profile=profile)
    at.run()
    assert at.slider(key="goals_target").value == 40000
    at.button_group(key="goals_example").set_value("Retirement").run()
    assert not at.exception
    assert (at.slider(key="goals_target").value, at.slider(key="goals_years").value, at.slider(key="goals_savings").value) == (
        500000, 30, 10000)
    assert at.selectbox(key="goals_profile_pick").value is None and "goals_change_ask" not in at.session_state
    assert any("4% rule of thumb" in c.value for c in at.caption)
    at.slider(key="goals_target").set_value(450000).run()                 # editable, and never offered to the profile
    assert not at.exception and "goals_change_ask" not in at.session_state
    at.selectbox(key="goals_profile_pick").set_value("House").run()       # back to the profile goal
    assert at.slider(key="goals_target").value == 40000 and at.button_group(key="goals_example").value is None


def test_return_scenarios_and_todays_money():
    at = _new(20)
    at.run()
    metrics = _goal_metrics(at)
    assert {"Cautious, 3%", "Moderate, 5%", "Optimistic, 7%"} <= set(metrics) and "Target in today's money" not in metrics
    cautious, optimistic = (float(metrics[k].strip("$").replace(",", "")) for k in ("Cautious, 3%", "Optimistic, 7%"))
    assert cautious < optimistic
    at.number_input(key="goals_scenario_cautious").set_value(1.0).run()
    assert "Cautious, 1%" in _goal_metrics(at)
    at.toggle(key="goals_real").set_value(True).run()
    assert not at.exception
    metrics = _goal_metrics(at)
    assert metrics["Target in today's money"] == "$44,193"                # $50,000 in 5 years at 2.5% a year
    assert float(metrics["Optimistic, 7%"].strip("$").replace(",", "")) < optimistic


def test_the_chance_of_reaching_a_goal_follows_the_swings_and_the_risk_tolerance():
    at = _new(20)
    at.run()
    metrics = _goal_metrics(at)
    share = lambda name: int(_goal_metrics(at)[name].rstrip("%"))   # noqa: E731
    assert 30 < share("Reached the target") < 55 < share("If you save 20% more")
    assert at.number_input(key="goals_swings_balanced").value == 10.0
    assert any("An illustration, not a forecast" in c.value for c in at.caption)
    middle = metrics["Middle result"]
    at.toggle(key="goals_real").set_value(True).run()
    assert not at.exception and _goal_metrics(at)["Middle result"] != middle          # shown in today's money
    assert _goal_metrics(at)["Reached the target"] == metrics["Reached the target"]   # the chance doesn't change
    at.number_input(key="goals_swings_balanced").set_value(0.0).run()
    assert _goal_metrics(at)["Reached the target"] == "100%"                          # no swings: the plan as worked out
    at.radio(key="goals_risk").set_value("Growth").run()
    assert at.number_input(key="goals_swings_growth").value == 15.0
    at.slider(key="goals_savings").set_value(100000).run()                            # already past the target
    assert not at.exception and "If you save 20% more" not in _goal_metrics(at)


def test_scenario_rows_start_from_savings_and_follow_each_return():
    from src.web_app.app import scenario_rows
    rows = scenario_rows(10000, 2, 1000, 100, {"Zero": 0.0, "Five": 5.0})
    assert rows["Zero"] == [1000, 2200, 3400] and rows["Five"][0] == 1000 and rows["Five"][-1] > 3400
    real = scenario_rows(10000, 2, 1000, 100, {"Zero": 0.0}, inflation=0.1)
    assert real["Zero"][2] == pytest.approx(3400 / 1.21)


# --------------------------------------------------------------------------- progress and links to Chat

def test_chat_progress_has_a_line_for_every_specialist_and_the_routing_and_checking_steps():
    from src.core.state import AGENT_NAMES
    from src.web_app.app import PROGRESS_STEPS
    assert set(AGENT_NAMES) | {"route", "synthesizer"} <= set(PROGRESS_STEPS)
    assert all(label.endswith("...") for label in PROGRESS_STEPS.values())


def _ask_link(at, key: str) -> str:
    """Click an "Ask in Chat" link: Chat opens with a question in its box, not yet sent. Returns the question."""
    asked = len(at.session_state["chat_history"])
    at.button(key=f"ask_in_chat_{key}").click().run()
    assert not at.exception and at.session_state["main_tabs"].endswith("Chat")
    assert len(at.session_state["chat_history"]) == asked                      # nothing is sent for the user
    box = at.chat_input[0].proto
    assert box.set_value
    return box.value


def test_ask_in_chat_links_fill_in_a_question_from_each_tab():
    from src.web_app.app import MARKETS_CHAT_QUESTION, PORTFOLIO_CHAT_QUESTION
    at = _new(30)
    at.session_state["main_tabs"] = ":material/menu_book: Knowledge"
    at.run()

    at.button(key="knowledge_article_roth-vs-traditional-ira").click().run()
    assert _ask_link(at, "article") == "Can you explain this in simple terms, with an example: Roth vs. Traditional IRA"

    next(t for t in at.text_input if t.key == "markets_ticker_input").set_value("AAPL")
    next(b for b in at.button if "Look up" in b.label).click().run()
    assert _ask_link(at, "markets") == MARKETS_CHAT_QUESTION.format(symbol="AAPL")

    assert _ask_link(at, "goals").startswith("I want $50,000 for my House deposit goal in 5 years.")

    _choose_sample(at, "balanced")
    assert _ask_link(at, "portfolio") == PORTFOLIO_CHAT_QUESTION


def test_the_goal_question_reads_naturally_and_chat_can_answer_it():
    from src.web_app.app import goal_chat_question
    assert goal_chat_question({"target": 8000.0, "name": "Car", "years": 1}) == (
        "I want $8,000 for my Car goal in 1 year. What would change how much I need to save?")
    assert goal_chat_question({"target": 1500.0, "name": "", "years": 2.5}).startswith("I want $1,500 for my goal in 2.5 years.")
    at = _new(20)
    at.run()
    at.chat_input[0].set_value(goal_chat_question({"target": 8000.0, "name": "Car", "years": 2})).run()
    assert at.session_state["chat_history"][-1]["turn"]["agents"] == ["goals"] and not at.exception


# --------------------------------------------------------------------------- the polish pass

def test_goal_sliders_show_dollars_and_a_percentage():
    at = _new()
    at.run()
    formats = {key: at.slider(key=key).proto.format for key in ("goals_target", "goals_savings", "goals_return_pct")}
    assert formats == {"goals_target": "dollar", "goals_savings": "dollar", "goals_return_pct": "%.1f%%"}


def test_money_columns_use_the_dollar_format_with_thousands_separators():
    """``$%.2f`` and ``$%.0f`` show $10000; Streamlit's "dollar" format shows $10,000."""
    for path in ("src/web_app/app.py", "src/web_app/profile_tab.py"):
        text = (Path(APP_PATH).parents[2] / path).read_text(encoding="utf-8")
        assert 'format="$%' not in text, path


def test_no_deprecated_use_container_width_is_left():
    for path in (Path(APP_PATH).parent).glob("*.py"):
        assert "use_container_width" not in path.read_text(encoding="utf-8"), path.name


def test_the_styles_cover_narrow_windows_and_dark_teal_text():
    from src.web_app.components import _STYLE_CSS
    narrow = _STYLE_CSS[_STYLE_CSS.index("@media (max-width: 640px)"):]
    assert ".clarifi-hero { flex-direction: column;" in narrow and "flex-shrink: 0" in narrow
    dark = _STYLE_CSS[_STYLE_CSS.index("teal *text*"):]
    for selector in ('[data-testid="stTab"][aria-selected="true"]', 'button[role="radio"][aria-checked="true"]',
                     '[data-testid="stSliderThumbValue"]'):
        assert selector in dark
    assert _contrast("#5EEAD4", _theme()["dark"]["backgroundColor"]) >= 4.5   # teal text on the dark page: WCAG AA


def test_markets_lookups_show_a_spinner():
    source = Path(APP_PATH).read_text(encoding="utf-8")
    for call in ("_lookup_quote(cleaned)", "_load_overview()", "_load_comparison(symbols)}"):
        before = source[:source.index("= " + call if call != "_load_comparison(symbols)}" else call)]
        assert "st.spinner(" in before.splitlines()[-1] or "st.spinner(" in before.splitlines()[-2], call


def test_the_chat_welcome_speaks_to_the_user_not_the_developer():
    at = _new()
    at.run()
    welcome = next(m.value for m in at.markdown if m.value.startswith("**Welcome"))
    assert "LangGraph" not in welcome and "Pick a question below" in welcome   # the questions sit under it


# ---------------------------------------------------------------- drawings, start states, headline numbers


def test_every_tab_opens_with_its_illustrated_header():
    from src.web_app.illustrations import TAB_HEADERS

    at = _new(20)
    at.run()
    assert not at.exception
    for tab_name, key in (("Profile", "profile"), ("Chat", "chat"), ("Portfolio", "portfolio"), ("Markets", "markets"),
                          ("Goals", "goals"), ("Knowledge", "knowledge")):
        tab = next(t for t in at.tabs if tab_name in t.label)
        first = next(m.value for m in tab.markdown if 'class="clarifi-tab-header"' in m.value)
        assert TAB_HEADERS[key][0] in first and 'class="clarifi-art"' in first, tab_name
    assert not at.subheader or all(s.value not in ("Ask ClariFi", "Portfolio Explorer", "Market Lookup",
                                                   "Savings Goal Planner") for s in at.subheader)


def test_the_chat_welcome_card_holds_the_examples_until_the_first_question():
    at = _new()
    at.run()
    assert any("Two speech bubbles" in m.value for m in at.markdown)
    next(b for b in at.button if b.key == "example_q_0").click().run()
    assert not at.exception and at.session_state["chat_history"]
    assert not any(m.value.startswith("**Welcome") for m in at.markdown)   # the card gives way to the answer
    assert any(b.key == "example_q_0" for b in at.button)                  # the questions stay, above the chat


def test_the_portfolio_start_state_offers_a_sample_or_an_upload():
    at = _portfolio_app()
    assert any("No portfolio loaded yet" in m.value and "A pie chart" in m.value for m in at.markdown)
    next(b for b in at.button if b.key == "portfolio_choose_upload").click().run()
    assert not at.exception and at.segmented_control(key="portfolio_mode").value == "Upload a file"
    next(b for b in at.button if b.key == "portfolio_try_sample").click().run()
    loaded = at.session_state["loaded_portfolio"]
    assert not at.exception and loaded["source"] == "sample" and loaded["name"] == "Balanced"   # the profile's risk
    assert at.segmented_control(key="portfolio_mode").value == "Sample"
    assert not any("No portfolio loaded yet" in m.value for m in at.markdown)


def test_the_portfolio_tiles_keep_their_labels_for_screen_readers():
    """The tiles' icons come from the stylesheet with an empty text alternative, so the labels stay plain."""
    from src.web_app.illustrations import ART_CSS

    at = _portfolio_app()
    _choose_sample(at, "big_tech_concentrated")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total value"] == "$81,575" and metrics["Holdings"] == "6"
    assert ART_CSS.count('/ "";') == 3


def test_the_markets_start_state_and_the_quote_heading():
    at = _new(20)
    at.run()
    assert any("Look up a ticker" in m.value and "Price bars" in m.value for m in at.markdown)
    next(t for t in at.text_input if t.key == "markets_ticker_input").set_value("AAPL")
    next(b for b in at.button if b.label == "Look up").click().run()
    assert not at.exception
    head = next(m.value for m in at.markdown if 'class="clarifi-quote-head"' in m.value)
    assert ">AAPL<" in head and "clarifi-change-pill" in head
    assert "% on Dec 11" in head and "today" not in head   # the sample price's own trading day
    assert not any("Look up a ticker" in m.value for m in at.markdown)


def test_the_goal_ring_shows_savings_against_the_target():
    at = _new(20)
    at.run()
    at.slider(key="goals_target").set_value(15000).run()
    at.slider(key="goals_savings").set_value(2000).run()
    assert not at.exception
    ring = next(m.value for m in at.markdown if 'class="clarifi-ring-card"' in m.value)
    assert "13% of the target saved" in ring and "&#36;2,000 of &#36;15,000" in ring


# ---------------------------------------------------------------- who routed each turn


@pytest.mark.parametrize("trace, mode, text, why", [
    ({"router": "llm", "confidence": 0.92}, "llm", "Routed by: LLM · 92%", "LLM classifier scored"),
    ({"router": "keyword"}, "llm", "Routed by: keyword rules", "couldn't be used for this turn"),
    ({"router": "keyword"}, "keyword", "Routed by: keyword rules", "turned off (router.mode: keyword)"),
    ({"router": "reply"}, "llm", "Routed by: your reply", "You said which one you meant"),
    ({"router": "button"}, "llm", "Routed by: a button", ""),
])
def test_route_badge_says_who_routed_and_why(trace, mode, text, why):
    from src.web_app.components import route_badge

    label, meaning = route_badge(trace, mode)
    assert label == text and why in meaning


def test_how_this_was_answered_shows_the_turns_cost():
    at = _new()
    at.run()
    next(b for b in at.button if b.key == "example_q_0").click().run()   # offline: no LLM call, so no tokens
    assert not at.exception
    assert any("Cost: `$0.0000`" in c.value for c in at.caption)      # gpt-4o-mini is priced in config.yaml


def test_every_chat_answer_shows_who_routed_it():
    at = _new()
    at.run()
    next(b for b in at.button if b.key == "example_q_0").click().run()   # offline: no key, so keyword rules route
    assert not at.exception
    row = next(m.value for m in at.markdown if 'class="clarifi-badge-row"' in m.value and "Routed by:" in m.value)
    assert "Agent: Finance Q&amp;A" in row and "Routed by: keyword rules" in row and 'title="The LLM classifier' in row
