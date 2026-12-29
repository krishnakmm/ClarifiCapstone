"""The tab drawings (src/web_app/illustrations.py): scenes, headers, start states, the goal ring and the
change pill. Plain HTML strings, so no app is run; tests/test_app.py checks them in the tabs."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pytest

from src.web_app import illustrations as art

TABS = ("profile", "chat", "knowledge", "goals", "portfolio", "markets")


@pytest.mark.parametrize("name", TABS)
def test_every_tab_has_a_scene_a_text_alternative_and_a_header(name):
    svg = art.scene_svg(name)
    root = ET.fromstring(svg)                                     # well-formed, so the browser draws it whole
    assert root.get("role") == "img" and root.get("aria-label") == art.SCENE_LABELS[name]
    assert root.find("{http://www.w3.org/2000/svg}title") is not None or "<title>" in svg
    title, sub = art.TAB_HEADERS[name]
    header = art.tab_header_html(name)
    assert 'role="heading" aria-level="2"' in header and title in header and sub in header


def test_scenes_use_only_the_themed_classes():
    """Every shape takes its colour from the stylesheet, so each scene follows the light and dark theme."""
    used = set(re.findall(r'class="(ca-[a-z]+)"', "".join(art.SCENES.values())))
    styled = set(re.findall(r"\.(ca-[a-z]+)", art.ART_CSS))
    assert used and used <= styled
    assert "fill=\"#" not in "".join(art.SCENES.values())        # no hard-coded colour in a drawing


def test_a_scene_scales_and_keeps_its_shape():
    assert 'width="132" height="88"' in art.scene_svg("goals", width=132)


def test_empty_state_text_is_escaped_and_dollars_never_read_as_maths():
    out = art.empty_state_html("markets", "Save <b>$5</b>", "From $10 to $20 & more")
    assert "<b>" not in out and "&lt;b&gt;" in out
    assert "$" not in out.split("</svg>", 1)[1] and "&#36;10" in out and "&amp; more" in out


@pytest.mark.parametrize("fraction, shown, arc", [
    (0.0, "0%", False), (0.004, "<1%", True), (0.133, "13%", True), (1.0, "100%", True), (2.5, "100%", True),
    (-1.0, "0%", False),
])
def test_the_progress_ring_is_clamped_and_labelled(fraction, shown, arc):
    svg = art.progress_ring_svg(fraction)
    ET.fromstring(svg)
    assert f'aria-label="{shown} of the target saved"' in svg.replace("&lt;", "<")
    assert ('class="ca-progress"' in svg) is arc


def test_goal_ring_shows_savings_against_the_target():
    out = art.goal_ring_html(2000, 15000)
    assert "13% of the target saved" in out and "&#36;2,000 of &#36;15,000" in out
    assert "0% of the target saved" in art.goal_ring_html(500, 0)   # no target: nothing to divide by


@pytest.mark.parametrize("change, pct, kind, arrow, text", [
    (1.5, 0.52, "up", "▲", "+0.52% on Dec 17"),
    (-2.0, -1.25, "down", "▼", "-1.25% on Dec 17"),
    (0.0, 0.0, "flat", "■", "+0.00% on Dec 17"),
])
def test_the_change_pill_reads_without_colour(change, pct, kind, arrow, text):
    pill = art.change_pill_html(change, pct, "2026-12-17")
    assert f"clarifi-change-{kind}" in pill and arrow in pill and text in pill


def test_the_quote_heading_is_escaped():
    out = art.quote_head_html("<X>", 1.0, 0.5, "2026-12-07")
    assert "&lt;X&gt;" in out and 'role="heading" aria-level="3"' in out and "+0.50% on Dec 7<" in out
