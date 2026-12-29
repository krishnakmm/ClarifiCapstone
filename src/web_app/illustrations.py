"""Light drawings for the tabs: an illustrated header per tab, start-state cards, and a progress ring.

Each drawing is a small two-colour scene, inline SVG written here: no image files and no outside services. Its
colours come from CSS variables in ``ART_CSS`` (brand teal and amber on the light page, lighter tints on the dark
one), so one drawing serves both themes. Every drawing carries a text alternative for screen readers.
"""
from __future__ import annotations

import html
from datetime import date

import streamlit as st

# Each scene's shapes, drawn on a 96 x 64 grid. Classes: ca-blob (tinted backdrop), ca-fill (teal), ca-soft
# (light teal), ca-acf (amber fill), ca-acs (amber line), ca-card (page-coloured card), ca-line (light teal line),
# ca-dot / ca-dotline (page-coloured marks on teal or amber), ca-trail (dashed amber path), ca-pole, ca-spark.
SCENES: dict[str, str] = {
    "profile": (
        '<ellipse class="ca-blob" cx="48" cy="34" rx="44" ry="28"/>'
        '<circle class="ca-fill" cx="34" cy="24" r="9"/>'
        '<path class="ca-fill" d="M17 54c0-11 7.5-17 17-17s17 6 17 17z"/>'
        '<rect class="ca-card" x="55" y="14" width="26" height="36" rx="5"/>'
        '<circle class="ca-acf" cx="62" cy="24" r="3.5"/><circle class="ca-acf" cx="62" cy="34" r="3.5"/>'
        '<circle class="ca-soft" cx="62" cy="44" r="3.5"/>'
        '<path class="ca-line" d="M68 24h8M68 34h8M68 44h6"/>'
        '<path class="ca-spark" d="M12 12l1.5 3 3 1.5-3 1.5-1.5 3-1.5-3-3-1.5 3-1.5z"/>'
    ),
    "chat": (
        '<ellipse class="ca-blob" cx="48" cy="34" rx="44" ry="28"/>'
        '<path class="ca-fill" d="M20 8h30a9 9 0 0 1 9 9v7a9 9 0 0 1-9 9H28l-8 7v-7.5A9 9 0 0 1 11 24v-7a9 9 0 0 1 9-9z"/>'
        '<circle class="ca-dot" cx="25" cy="20.5" r="2.4"/><circle class="ca-dot" cx="35" cy="20.5" r="2.4"/>'
        '<circle class="ca-dot" cx="45" cy="20.5" r="2.4"/>'
        '<path class="ca-acf" d="M48 32h28a8 8 0 0 1 8 8v6a8 8 0 0 1-8 8h-2v6l-7-6H48a8 8 0 0 1-8-8v-6a8 8 0 0 1 8-8z"/>'
        '<path class="ca-dotline" d="M49 41h22M49 47h14"/>'
        '<path class="ca-spark" d="M86 12l1.5 3 3 1.5-3 1.5-1.5 3-1.5-3-3-1.5 3-1.5z"/>'
    ),
    "knowledge": (
        '<ellipse class="ca-blob" cx="48" cy="36" rx="44" ry="26"/>'
        '<path class="ca-card" d="M48 30c-8-4.5-18-5.5-28-3v26c10-2.5 20-1.5 28 3 8-4.5 18-5.5 28-3V27c-10-2.5-20-1.5-28 3z"/>'
        '<path class="ca-fill" d="M48 30v26c-8-4.5-18-5.5-28-3V27c10-2.5 20-1.5 28 3z"/>'
        '<path class="ca-line" d="M54 36h14M54 42h14M54 48h10"/>'
        '<circle class="ca-acf" cx="48" cy="13" r="7"/>'
        '<path class="ca-acs" d="M48 2v1M37 13h-2M61 13h-2M40 5.5l-1.4-1.4M56 5.5l1.4-1.4"/>'
    ),
    "goals": (
        '<ellipse class="ca-blob" cx="48" cy="36" rx="44" ry="26"/>'
        '<path class="ca-soft" d="M4 58l26-26 14 12 14-20 34 34z"/>'
        '<path class="ca-fill" d="M44 58l14-34 30 34z"/>'
        '<path class="ca-trail" d="M10 58c14-2 18-12 26-14s14-8 22-18"/>'
        '<path class="ca-pole" d="M58 24V6"/>'
        '<path class="ca-acf" d="M58 6h16l-4.5 5 4.5 5H58z"/>'
        '<path class="ca-spark" d="M14 14l1.5 3 3 1.5-3 1.5-1.5 3-1.5-3-3-1.5 3-1.5z"/>'
    ),
    "portfolio": (
        '<ellipse class="ca-blob" cx="48" cy="34" rx="44" ry="28"/>'
        '<circle class="ca-soft" cx="42" cy="35" r="22"/>'
        '<path class="ca-fill" d="M42 35V13a22 22 0 0 1 20.68 29.52z"/>'
        '<path class="ca-acf" d="M42 35l20.68 7.52a22 22 0 0 1-14.99 13.73z" transform="translate(2 2.2)"/>'
        '<circle class="ca-card" cx="42" cy="35" r="8"/>'
        '<path class="ca-spark" d="M80 14l1.5 3 3 1.5-3 1.5-1.5 3-1.5-3-3-1.5 3-1.5z"/>'
    ),
    "markets": (
        '<ellipse class="ca-blob" cx="48" cy="36" rx="44" ry="26"/>'
        '<rect class="ca-soft" x="18" y="38" width="10" height="18" rx="2.5"/>'
        '<rect class="ca-fill" x="34" y="30" width="10" height="26" rx="2.5"/>'
        '<rect class="ca-soft" x="50" y="35" width="10" height="21" rx="2.5"/>'
        '<rect class="ca-fill" x="66" y="22" width="10" height="34" rx="2.5"/>'
        '<path class="ca-acs" d="M14 32l16-10 16 6 26-20"/>'
        '<circle class="ca-acf" cx="72" cy="8" r="4"/>'
        '<path class="ca-line" d="M10 57h78"/>'
    ),
}

SCENE_LABELS: dict[str, str] = {
    "profile": "A person beside a short checklist",
    "chat": "Two speech bubbles",
    "knowledge": "An open book with a lightbulb above it",
    "goals": "A path climbing a mountain to a flag",
    "portfolio": "A pie chart with one slice pulled out",
    "markets": "Price bars with a rising line",
}

# Each tab's header: (title, one line on what the tab is for).
TAB_HEADERS: dict[str, tuple[str, str]] = {
    "profile": ("Your profile", "Tell ClariFi a little about you, so every answer fits your level and goals."),
    "chat": ("Ask ClariFi", "Ask any investing question in plain words. Six specialist coaches answer, with sources."),
    "knowledge": ("Learn the basics", "Short articles and a glossary on money and investing, written for beginners "
                  "and checked against the sources they list."),
    "goals": ("Plan a savings goal", "See how much to save each month to reach a goal, and what changes it."),
    "portfolio": ("Explore a portfolio", "Load a sample or your own holdings to see the mix, the risk and what it means."),
    "markets": ("Look up the markets", "Prices, key figures and trends for any ticker, explained simply."),
}

ART_CSS = """
  .clarifi-art { --ca-ink: #0F766E; --ca-ac: #B45309; --ca-acf: #D97706; --ca-tint: rgba(15, 118, 110, 0.10);
    --ca-soft: rgba(15, 118, 110, 0.30); --ca-card: #FFFFFF; --ca-cardline: rgba(15, 118, 110, 0.45); flex: none; }
  @media (prefers-color-scheme: dark) {
    .clarifi-art { --ca-ink: #5EEAD4; --ca-ac: #FBBF24; --ca-acf: #F59E0B; --ca-tint: rgba(94, 234, 212, 0.10);
      --ca-soft: rgba(94, 234, 212, 0.30); --ca-card: #111A2E; --ca-cardline: rgba(94, 234, 212, 0.45); }
  }
  .clarifi-art .ca-blob { fill: var(--ca-tint); }
  .clarifi-art .ca-fill { fill: var(--ca-ink); }
  .clarifi-art .ca-soft { fill: var(--ca-soft); }
  .clarifi-art .ca-acf { fill: var(--ca-acf); }
  .clarifi-art .ca-card { fill: var(--ca-card); stroke: var(--ca-cardline); stroke-width: 1.5; }
  .clarifi-art .ca-line { stroke: var(--ca-soft); stroke-width: 3; stroke-linecap: round; fill: none; }
  .clarifi-art .ca-dot { fill: var(--ca-card); }
  .clarifi-art .ca-dotline { stroke: var(--ca-card); stroke-width: 3; stroke-linecap: round; fill: none; opacity: 0.85; }
  .clarifi-art .ca-acs { stroke: var(--ca-ac); stroke-width: 2.6; stroke-linecap: round; stroke-linejoin: round; fill: none; }
  .clarifi-art .ca-trail { stroke: var(--ca-ac); stroke-width: 2.4; stroke-dasharray: 3 4; stroke-linecap: round; fill: none; }
  .clarifi-art .ca-pole { stroke: var(--ca-ink); stroke-width: 2.6; stroke-linecap: round; }
  .clarifi-art .ca-spark { fill: var(--ca-acf); opacity: 0.8; }
  .clarifi-art .ca-track { fill: none; stroke: var(--ca-soft); stroke-width: 7; opacity: 0.6; }
  .clarifi-art .ca-progress { fill: none; stroke: var(--ca-ink); stroke-width: 7; stroke-linecap: round; }
  .clarifi-art .ca-ring-text { fill: currentColor; font-size: 15px; font-weight: 700; }
  .clarifi-tab-header {
    display: flex; align-items: center; gap: 16px; padding: 10px 16px; margin: 0 0 12px;
    border-radius: 14px; border: 1px solid rgba(15, 118, 110, 0.22);
    background: linear-gradient(135deg, rgba(15, 118, 110, 0.08), rgba(217, 119, 6, 0.06));
  }
  .clarifi-tab-title { margin: 0; font-size: 1.3rem; font-weight: 700; letter-spacing: -0.015em; line-height: 1.25; }
  .clarifi-tab-sub { margin: 2px 0 0; font-size: 0.9rem; opacity: 0.85; }
  .clarifi-empty { display: flex; align-items: center; gap: 18px; padding: 6px 4px; }
  .clarifi-empty-title { margin: 0; font-size: 1.05rem; font-weight: 700; }
  .clarifi-empty-text { margin: 3px 0 0; font-size: 0.92rem; opacity: 0.85; }
  .clarifi-ring-card { display: flex; align-items: center; gap: 12px; padding: 10px 12px; min-height: 104px;
    border-radius: 0.75rem; border: 1px solid rgba(15, 118, 110, 0.35); background: rgba(15, 118, 110, 0.07); }
  .clarifi-ring-label { margin: 0; font-size: 0.875rem; }
  .clarifi-ring-note { margin: 2px 0 0; font-size: 0.8rem; opacity: 0.8; }
  .clarifi-change-pill { display: inline-flex; align-items: center; gap: 4px; margin-left: 10px; padding: 2px 10px;
    border-radius: 999px; font-size: 0.85rem; font-weight: 600; vertical-align: middle; border: 1px solid currentColor; }
  .clarifi-change-up { color: #047857; background: rgba(4, 120, 87, 0.10); }
  .clarifi-change-down { color: #B91C1C; background: rgba(185, 28, 28, 0.08); }
  .clarifi-change-flat { color: #475569; background: rgba(71, 85, 105, 0.10); }
  @media (prefers-color-scheme: dark) {
    .clarifi-change-up { color: #6EE7B7; }
    .clarifi-change-down { color: #FCA5A5; }
    .clarifi-change-flat { color: #CBD5E1; }
  }
  /* Chat's welcome card: the example questions as larger cards before the first message. */
  .st-key-chat_welcome .st-key-example_chips button {
    border-radius: 0.75rem; min-height: 2.8rem; padding: 0.4rem 1rem;
  }
  /* Goals: the monthly saving is the figure that matters most, so it's larger and in the brand teal. */
  .st-key-goal_headline [data-testid="stColumn"]:first-child [data-testid="stMetricValue"] {
    font-size: 2.2rem; color: #0F766E;
  }
  @media (prefers-color-scheme: dark) {
    .st-key-goal_headline [data-testid="stColumn"]:first-child [data-testid="stMetricValue"] { color: #5EEAD4; }
  }
  /* Portfolio: an icon on each headline tile. Drawn by the stylesheet with an empty text alternative, so the
     tiles' labels stay as they are and screen readers don't read the icon's name. */
  .st-key-portfolio_tiles [data-testid="stMetricLabel"]::before {
    font-family: "Material Symbols Rounded"; font-size: 1.15rem; vertical-align: -0.2rem; margin-right: 6px;
    color: #0F766E;
  }
  @media (prefers-color-scheme: dark) {
    .st-key-portfolio_tiles [data-testid="stMetricLabel"]::before { color: #5EEAD4; }
  }
  .st-key-portfolio_tiles [data-testid="stColumn"]:nth-child(1) [data-testid="stMetricLabel"]::before {
    content: "account_balance_wallet" / "";
  }
  .st-key-portfolio_tiles [data-testid="stColumn"]:nth-child(2) [data-testid="stMetricLabel"]::before {
    content: "format_list_numbered" / "";
  }
  .st-key-portfolio_tiles [data-testid="stColumn"]:nth-child(3) [data-testid="stMetricLabel"]::before {
    content: "star" / "";
  }
  .st-key-portfolio_tiles [data-testid="stMetricValue"] { font-size: 1.9rem; }
  /* Markets: the key figures include words and a price range, so they're smaller to fit on one line. */
  .st-key-market_overview [data-testid="stMetric"] { background: transparent; }   /* the small chart paints the page's colour */
  .st-key-key_figures [data-testid="stMetricValue"] { font-size: 1.25rem; font-weight: 600; }
  .clarifi-quote-head { display: flex; align-items: center; flex-wrap: wrap; gap: 4px; margin: 0.4rem 0 0.5rem; }
  .clarifi-quote-symbol { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.01em; }
  @media (max-width: 640px) {
    .clarifi-tab-header, .clarifi-empty { gap: 10px; }
    .clarifi-tab-header .clarifi-art { width: 60px; height: 40px; }
    .clarifi-tab-title { font-size: 1.12rem; }
  }
"""


def scene_svg(name: str, width: int = 84) -> str:
    """One scene as an inline SVG, ``width`` pixels wide, with its text alternative."""
    label = html.escape(SCENE_LABELS[name])
    height = round(width * 64 / 96)
    return (f'<svg class="clarifi-art" viewBox="0 0 96 64" width="{width}" height="{height}" role="img" '
            f'aria-label="{label}"><title>{label}</title>{SCENES[name]}</svg>')


def _text(value: str) -> str:
    """Escaped for HTML; dollar signs as entities, so Streamlit's Markdown never reads them as maths."""
    return html.escape(value).replace("$", "&#36;")


def tab_header_html(name: str) -> str:
    title, sub = TAB_HEADERS[name]
    return (f'<div class="clarifi-tab-header">{scene_svg(name)}<div>'
            f'<div class="clarifi-tab-title" role="heading" aria-level="2">{_text(title)}</div>'
            f'<div class="clarifi-tab-sub">{_text(sub)}</div></div></div>')


def render_tab_header(name: str) -> None:
    """The tab's illustrated header: its drawing, title and what it's for."""
    st.markdown(tab_header_html(name), unsafe_allow_html=True)


def empty_state_html(name: str, title: str, text: str) -> str:
    return (f'<div class="clarifi-empty">{scene_svg(name, width=132)}<div>'
            f'<div class="clarifi-empty-title">{_text(title)}</div>'
            f'<div class="clarifi-empty-text">{_text(text)}</div></div></div>')


def render_empty_state(name: str, title: str, text: str) -> None:
    """A friendly start state: a larger drawing with a short title and what to do next."""
    st.markdown(empty_state_html(name, title, text), unsafe_allow_html=True)


def progress_ring_svg(fraction: float, size: int = 64) -> str:
    """A ring filled to ``fraction`` (clamped to 0-1), with the percentage in the middle."""
    pct = max(0.0, min(1.0, fraction)) * 100
    shown = f"{pct:.0f}%" if pct >= 1 or pct == 0 else "<1%"
    arc = (f'<circle class="ca-progress" cx="32" cy="32" r="26" pathLength="100" stroke-dasharray="{pct:.1f} 100" '
           'transform="rotate(-90 32 32)"/>') if pct > 0 else ""
    return (f'<svg class="clarifi-art" viewBox="0 0 64 64" width="{size}" height="{size}" role="img" '
            f'aria-label="{html.escape(shown)} of the target saved"><circle class="ca-track" cx="32" cy="32" r="26"/>{arc}'
            f'<text class="ca-ring-text" x="32" y="37.5" text-anchor="middle">{html.escape(shown)}</text></svg>')


def goal_ring_html(savings: float, target: float) -> str:
    fraction = savings / target if target > 0 else 0.0
    return (f'<div class="clarifi-ring-card">{progress_ring_svg(fraction)}<div>'
            f'<div class="clarifi-ring-label">Saved so far</div>'
            f'<div class="clarifi-ring-note">{_text(f"${savings:,.0f} of ${target:,.0f}")}</div></div></div>')


def render_goal_ring(savings: float, target: float) -> None:
    """How much of the goal's target the current savings already cover, as a ring."""
    st.markdown(goal_ring_html(savings, target), unsafe_allow_html=True)


def change_pill_html(change: float, change_pct: float, trading_day: str) -> str:
    """A day's move as a pill: an arrow and the sign as well as colour, so it reads without colour too.
    It names the trading day (an ISO date), since the price may not be today's."""
    day = date.fromisoformat(trading_day)
    if change > 0:
        kind, arrow = "up", "▲"
    elif change < 0:
        kind, arrow = "down", "▼"
    else:
        kind, arrow = "flat", "■"
    return (f'<span class="clarifi-change-pill clarifi-change-{kind}"><span aria-hidden="true">{arrow}</span>'
            f'{change_pct:+.2f}% on {day:%b} {day.day}</span>')


def quote_head_html(symbol: str, change: float, change_pct: float, trading_day: str) -> str:
    return (f'<div class="clarifi-quote-head"><span class="clarifi-quote-symbol" role="heading" aria-level="3">'
            f'{html.escape(symbol)}</span>{change_pill_html(change, change_pct, trading_day)}</div>')
