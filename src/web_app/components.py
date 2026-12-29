"""Reusable branded UI components for ClariFi."""
from __future__ import annotations

import html
from datetime import datetime, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import streamlit as st

from src.core.config import get_settings
from src.core.state import AgentName, Citation, Freshness, TurnResult
from src.web_app.illustrations import ART_CSS

# ClariFi Brand Palette — "Clarity Teal & Warm Amber"
BRAND_COLORS = {
    "teal": "#0F766E",
    "teal_light": "#14B8A6",
    "amber": "#B45309",
    "amber_light": "#D97706",
    "indigo": "#4338CA",
    "emerald": "#047857",
    "sky": "#0369A1",
    "violet": "#6D28D9",
    "slate": "#475569",
}

# Chart series colours. Each stays at least 3:1 (WCAG's level for chart graphics) against both the
# light page (#FFFFFF) and the dark one (#0B1220), so one palette serves both modes. Indigo and
# violet are lighter than their BRAND_COLORS namesakes, which dropped to about 2.5:1 on dark.
# Chat icons: Streamlit's default question (red) and answer (orange) icons were too alike. Indigo for the
# question, brand teal for the answer; white icons on each meet WCAG AA (4.5:1), and each stays 3:1 against
# the light and the dark page. Applied by _STYLE_CSS.
CHAT_USER_COLOR = "#5B54E8"
CHAT_ASSISTANT_COLOR = "#0F766E"
# The main tabs' session-state key, and the labels of tabs that links open.
TABS_KEY = "main_tabs"
CHAT_INPUT_KEY = "chat_box"   # the Chat tab's message box; setting it fills in a question
CHAT_TAB = ":material/chat: Chat"
KNOWLEDGE_TAB = ":material/menu_book: Knowledge"
KNOWLEDGE_OPEN_KEY = "knowledge_open"   # the id of the article open in the Knowledge tab
GOALS_TAB = ":material/flag: Goals"
MARKETS_TAB = ":material/trending_up: Markets"

CHART_PALETTE = [
    "#0F766E",  # Clarity Teal
    "#0369A1",  # Deep Sky
    "#D97706",  # Warm Amber
    "#6366F1",  # Indigo
    "#047857",  # Emerald
    "#8B5CF6",  # Violet
]

AGENT_META: dict[AgentName, dict[str, str]] = {
    "finance_qa": {"label": "Finance Q&A", "icon": "school", "color": "teal"},
    "portfolio": {"label": "Portfolio Analysis", "icon": "pie_chart", "color": "indigo"},
    "market": {"label": "Market Analysis", "icon": "trending_up", "color": "green"},
    "goals": {"label": "Goal Planning", "icon": "flag", "color": "orange"},
    "news": {"label": "News Synthesizer", "icon": "newspaper", "color": "blue"},
    "tax_qa": {"label": "Tax Education", "icon": "account_balance", "color": "violet"},
}

FRESHNESS_META: dict[str, dict[str, str]] = {
    "live": {"label": "Live", "icon": "sensors", "color": "green"},
    "cached": {"label": "Cached", "icon": "cached", "color": "blue"},
    "fallback": {"label": "Fallback / Sample", "icon": "inventory_2", "color": "orange"},
}

BRAND_LOGO_SVG = """
<svg width="42" height="42" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="ClariFi logo">
  <defs>
    <linearGradient id="clarifiBg" x1="4" y1="4" x2="44" y2="44" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0F766E"/>
      <stop offset="100%" stop-color="#0D9488"/>
    </linearGradient>
    <linearGradient id="clarifiSpark" x1="14" y1="32" x2="36" y2="14" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#FDE68A"/>
      <stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="44" height="44" rx="12" fill="url(#clarifiBg)"/>
  <path d="M12 31L20.5 22.5L26 27L35.5 16.5" stroke="url(#clarifiSpark)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M29.5 16.5H35.5V22.5" stroke="url(#clarifiSpark)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="12" cy="31" r="2.2" fill="#FEF3C7"/>
</svg>
""".strip()

_STYLE_CSS = """
<style>
  .clarifi-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 14px 18px;
    border-radius: 14px;
    border: 1px solid rgba(15, 118, 110, 0.28);
    background: linear-gradient(135deg, rgba(15, 118, 110, 0.10), rgba(217, 119, 6, 0.08));
    margin-bottom: 14px;
  }
  .clarifi-hero-left {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .clarifi-hero-title {
    margin: 0;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    line-height: 1.2;
  }
  .clarifi-hero-sub {
    margin: 3px 0 0;
    font-size: 0.9rem;
  }
  .clarifi-disclaimer {
    margin-top: 8px;
    padding: 9px 12px;
    border-radius: 10px;
    border-left: 3px solid #B45309;
    background: rgba(180, 83, 9, 0.08);
    font-size: 0.82rem;
    line-height: 1.45;
  }
  .clarifi-disclaimer-notes { margin-top: 6px; }
  .clarifi-disclaimer-notes ul { margin: 2px 0 0 0; padding-left: 1.2rem; }
  .clarifi-disclaimer-notes li { margin: 0; }
  .clarifi-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
  }
  .clarifi-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid currentColor;
  }
  .clarifi-badge-teal { color: #0F766E; background: rgba(15, 118, 110, 0.10); }
  .clarifi-badge-indigo { color: #4338CA; background: rgba(67, 56, 202, 0.10); }
  .clarifi-badge-green { color: #047857; background: rgba(4, 120, 87, 0.10); }
  .clarifi-badge-orange { color: #B45309; background: rgba(180, 83, 9, 0.12); }
  .clarifi-badge-blue { color: #0369A1; background: rgba(3, 105, 161, 0.10); }
  .clarifi-badge-violet { color: #6D28D9; background: rgba(109, 40, 217, 0.10); }
  .clarifi-badge-gray { color: #475569; background: rgba(71, 85, 105, 0.10); }
  @media (prefers-color-scheme: dark) {
    .clarifi-badge-teal { color: #5EEAD4; }
    .clarifi-badge-indigo { color: #A5B4FC; }
    .clarifi-badge-green { color: #6EE7B7; }
    .clarifi-badge-orange { color: #FCD34D; }
    .clarifi-badge-blue { color: #7DD3FC; }
    .clarifi-badge-violet { color: #C4B5FD; }
    .clarifi-badge-gray { color: #CBD5E1; }
  }
  /* Sidebar spacing. No negative margins: they pulled captions over the "About you" heading. */
  section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.5rem; }
  section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0.75rem; }
  section[data-testid="stSidebar"] hr { margin: 0.75rem 0; }
  section[data-testid="stSidebar"] h5 { padding: 0.25rem 0 0.25rem; }
  .clarifi-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 0 14px;
  }
  .clarifi-sidebar-brand-name {
    font-size: 1.15rem;
    font-weight: 700;
    margin: 0;
    line-height: 1.1;
  }
  .clarifi-sidebar-brand-tag {
    font-size: 0.78rem;
    margin: 2px 0 0;
  }
  /* Captions and helper text: Streamlit draws them at ~60% of the text colour, about 3.7:1 on
     white. Use the theme's own text colour at 80% instead: about 10:1, still clearly secondary,
     and right in light and dark mode alike. */
  [data-testid="stCaptionContainer"] {
    color: inherit !important;
    opacity: 0.8;
  }
  /* Top of the page: Streamlit leaves ~6rem above the content for its header bar. The bar stays
     (it holds the button that reopens a collapsed sidebar), but the banner now starts ~2rem down. */
  [data-testid="stMainBlockContainer"] {
    padding-top: 2rem;
  }
  /* Section headings: more room above, so each part of a tab starts clearly. */
  [data-testid="stMainBlockContainer"] h3,
  [data-testid="stMainBlockContainer"] h4 {
    padding-top: 0.9rem;
  }
  /* Chat icons: indigo question, teal answer (CHAT_USER_COLOR, CHAT_ASSISTANT_COLOR); the icons stay. */
  [data-testid="stChatMessageAvatarUser"] { background-color: #5B54E8 !important; color: #FFFFFF !important; }
  [data-testid="stChatMessageAvatarAssistant"] { background-color: #0F766E !important; color: #FFFFFF !important; }
  /* Metric cards: a light brand-teal tint and border, so the numbers stand out from the page.
     Translucent, so it works on the light and the dark background alike. */
  [data-testid="stMetric"] {
    background: rgba(15, 118, 110, 0.07);
    border-color: rgba(15, 118, 110, 0.35) !important;
    border-radius: 0.75rem;
  }
  /* A long value wraps; Streamlit would cut it off with "…". */
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { white-space: normal !important; overflow-wrap: break-word; }
  /* Example questions as chips: rounded, compact, teal-edged; filled teal on hover. */
  .st-key-example_chips button {
    border-radius: 999px;
    border-color: rgba(15, 118, 110, 0.45);
    background: rgba(15, 118, 110, 0.06);
    min-height: 2.1rem;
    padding: 0.2rem 0.9rem;
  }
  .st-key-example_chips button:hover {
    border-color: #0F766E;
    background: rgba(15, 118, 110, 0.14);
  }
  /* A link to another tab, at the end of a sentence (render_tab_note): a button that reads as a link. */
  [class*="st-key-tab_link_"] { margin-left: -0.6rem; }
  /* Narrow windows: the banner stacks, the logo keeps its size, the link that wraps lines up. */
  @media (max-width: 640px) {
    .clarifi-hero { flex-direction: column; align-items: flex-start; gap: 10px; padding: 12px 14px; }
    .clarifi-hero-left { align-items: flex-start; }
    .clarifi-hero-left svg { flex-shrink: 0; width: 36px; height: 36px; }
    .clarifi-hero-title { font-size: 1.15rem; }
    [class*="st-key-tab_link_"] { margin-left: 0; }
  }
  /* Dark theme: the brand teal is kept for buttons, where white text needs it, but teal *text* on the
     dark page is lightened to the dark theme's link colour so it stays readable. */
  @media (prefers-color-scheme: dark) {
    [data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] p,
    button[role="radio"][aria-checked="true"], button[role="radio"][aria-checked="true"] p,
    [data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {
      color: #5EEAD4;
    }
  }
  [class*="st-key-tab_link_"] button, [class*="st-key-tab_link_"] button p { font-size: 1rem; }
  [class*="st-key-tab_link_"] button {
    min-height: 0;
    padding: 0;
    text-decoration: underline;
    text-underline-offset: 3px;
  }
""" + ART_CSS + """
</style>
""".strip()


def inject_brand_styles() -> None:
    """Inject ClariFi's theme-aware brand CSS once per run."""
    st.markdown(_STYLE_CSS, unsafe_allow_html=True)


def render_brand_header() -> None:
    """Render the top ClariFi hero banner with its SVG logo mark."""
    st.markdown(
        f"""
        <div class="clarifi-hero">
          <div class="clarifi-hero-left">
            {BRAND_LOGO_SVG}
            <div>
              <div class="clarifi-hero-title">ClariFi — Your AI Financial Literacy Coach</div>
              <div class="clarifi-hero-sub">Plain-language investing education grounded in calculators, market context, and transparent sources.</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render the compact ClariFi logo block at the top of the sidebar."""
    st.markdown(
        f"""
        <div class="clarifi-sidebar-brand">
          {BRAND_LOGO_SVG}
          <div>
            <div class="clarifi-sidebar-brand-name">ClariFi</div>
            <div class="clarifi-sidebar-brand-tag">Clarity for beginner investors</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _badge_html(label: str, color_key: str, title: str = "") -> str:
    safe_label = html.escape(label)
    tip = f' title="{html.escape(title)}"' if title else ""
    return f'<span class="clarifi-badge clarifi-badge-{color_key}"{tip}>{safe_label}</span>'


# Who chose the agents for a turn (the trace's ``router``), as a short label for Chat and the Admin tab's Metrics.
ROUTER_LABELS: dict[str, str] = {
    "llm": "LLM",
    "keyword": "Keyword rules",
    "reply": "Your reply",
    "follow_up": "The last answer",
    "button": "A button",
    "guard": "Input check",
    "permission": "Waiting for permission",
}


def router_label(router: Any) -> str:
    return ROUTER_LABELS.get(str(router), str(router or "—"))


def route_badge(trace: dict[str, Any], router_mode: str) -> tuple[str, str]:
    """(badge text, what it means) for who routed a Chat turn. Keyword rules say why the LLM didn't choose."""
    router = trace.get("router")
    if router == "llm":
        return f"Routed by: LLM · {float(trace.get('confidence') or 0):.0%}", (
            "The LLM classifier scored each kind of question, and the clearest ones answered.")
    if router == "keyword":
        why = ("The LLM classifier is turned off (router.mode: keyword)." if router_mode == "keyword" else
               "The LLM classifier couldn't be used for this turn (offline mode, no key, or an error), so keyword rules chose.")
        return "Routed by: keyword rules", why
    if router == "reply":
        return "Routed by: your reply", "You said which one you meant, so no classifier was needed."
    if router == "follow_up":
        return "Routed by: the last answer", "You asked about the last answer, so the agent that wrote it replied."
    return f"Routed by: {router_label(router).lower()}", ""


def render_agent_badges(agents: list[AgentName], route: tuple[str, str] | None = None) -> None:
    """Render named + colored badges for the specialist agent(s) that answered, and who routed the turn."""
    badges = [_badge_html(f"Agent: {AGENT_META.get(a, {'label': str(a)})['label']}", AGENT_META.get(a, {}).get("color", "teal"))
              for a in agents] or [_badge_html("ClariFi Coach · Scope & Guidance", "gray")]
    if route:
        badges.append(_badge_html(route[0], "gray", route[1]))
    st.markdown(f'<div class="clarifi-badge-row">{"".join(badges)}</div>', unsafe_allow_html=True)


def user_timezone() -> tzinfo | None:
    """The browser's time zone (``st.context.timezone``), or None when it isn't known, in which
    case times are shown in the server's local zone."""
    name = getattr(st.context, "timezone", None)
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None


def format_local_time(iso: str | None, tz: tzinfo | None = None) -> str:
    """An ISO timestamp as ``YYYY-MM-DD HH:MM <zone>`` in ``tz`` (default: the server's local zone).

    A timestamp without a zone is taken as UTC. Text that isn't a timestamp is returned as is."""
    if not iso:
        return ""
    try:
        moment = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    local = moment.astimezone(tz) if tz is not None else moment.astimezone()
    return local.strftime("%Y-%m-%d %H:%M %Z").strip()


def render_freshness_badge(freshness: Freshness | dict[str, Any] | None, fetched_at: str | None = None) -> None:
    """Render a data freshness badge using words, provider name, timestamp, and color.

    With ``fetched_at`` (when the data was fetched), the badge shows that time in the user's local
    time zone; without it (sample data), it shows the data's own ``as_of`` date."""
    if not freshness:
        return
    status = str(freshness.get("status", "fallback")).lower()
    meta = FRESHNESS_META.get(status, FRESHNESS_META["fallback"])
    provider = str(freshness.get("provider", "sample_data"))
    as_of = str(freshness.get("as_of", ""))
    if fetched_at or "T" in as_of:   # a timestamp (not just a date): show it in local time
        as_of = format_local_time(fetched_at or as_of, user_timezone())
    label = f"{meta['label']} · {provider}" + (f" · as of {as_of}" if as_of else "")
    st.markdown(
        f'<div class="clarifi-badge-row">{_badge_html(label, meta["color"])}</div>',
        unsafe_allow_html=True,
    )


def _open_article(article_id: str) -> None:
    st.session_state[KNOWLEDGE_OPEN_KEY] = article_id
    st.session_state[TABS_KEY] = KNOWLEDGE_TAB


def render_citations(citations: list[Citation], key: str) -> None:
    """Render knowledge-base and news citations below an answer. A news source links to its page; a knowledge-base
    one opens its article in the Knowledge tab. ``key`` must differ between the answers on the page."""
    if not citations:
        return
    st.markdown("**Sources**")
    with st.container(gap=None):
        for idx, cite in enumerate(citations, start=1):
            title = cite.get("title", "Untitled Source")
            source = cite.get("source", "ClariFi")
            category = cite.get("category")
            cat_note = f" ({category})" if category else ""
            if url := cite.get("url"):
                st.markdown(f"{idx}. [{title}]({url})" + (f" — {source}" if source else ""))
            elif article_id := cite.get("article_id"):
                st.button(f"{idx}\\. :green[{title}]{cat_note}", key=f"source_{key}_{idx}", type="tertiary",
                          icon=":material/article:", on_click=_open_article, args=(article_id,),
                          help=f"{source}: opens the article in the Knowledge tab.")
            else:
                st.markdown(f"{idx}. **{title}** — {source}{cat_note}")


def _open_tab(tab: str) -> None:
    st.session_state[TABS_KEY] = tab


def render_tab_note(text: str, icon: str, link: str, tab: str, key: str, label: str | None = None) -> None:
    """A one-line note, after an optional label, that ends in a link to another tab. Green
    because Streamlit adapts it to dark mode."""
    with st.container(horizontal=True, wrap=True, gap="small", vertical_alignment="center"):
        if label:
            st.markdown(label, width="content")
        st.markdown(f":green[{icon} {text}]", width="content")
        st.button(f":green[**{link}**]", key=f"tab_link_{key}", type="tertiary", on_click=_open_tab, args=(tab,))


def _ask_in_chat(question: str) -> None:
    st.session_state[CHAT_INPUT_KEY] = question
    st.session_state[TABS_KEY] = CHAT_TAB


def render_ask_in_chat(label: str, question: str, key: str) -> None:
    """A link that opens Chat with ``question`` filled in, ready to send or edit. Nothing is sent until
    the user sends it."""
    st.button(label, key=f"ask_in_chat_{key}", icon=":material/forum:", type="tertiary", on_click=_ask_in_chat,
              args=(question,), help=f"Opens Chat with this question filled in, ready to send or edit: {question}")


def render_disclaimer(text: str, notes: list[str] | None = None) -> None:
    """Render the mandatory educational disclaimer inside a calm callout, with any notes about this answer.
    Dollar signs are encoded: Streamlit reads $...$ as a formula."""
    safe_text = html.escape(text)
    extra = "".join(f"<li>{html.escape(note).replace('$', '&#36;')}</li>" for note in notes or [])
    listed = f'<div class="clarifi-disclaimer-notes"><strong>About this answer:</strong><ul>{extra}</ul></div>' if extra else ""
    st.markdown(
        f'<div class="clarifi-disclaimer"><strong>Educational Notice:</strong> {safe_text}{listed}</div>',
        unsafe_allow_html=True,
    )


def format_cost(usd: Any) -> str:
    """A turn's estimated cost in dollars, or "unknown" when its model has no price in config.yaml."""
    if not isinstance(usd, (int, float)) or isinstance(usd, bool):
        return "unknown"
    return f"${usd:,.2f}" if usd >= 1 else f"${usd:.4f}"


def metric_row(metrics: dict[str, Any]) -> None:
    """Render a responsive row of bordered metric cards from a label -> value mapping."""
    if not metrics:
        return
    cols = st.columns(len(metrics))
    for col, (label, spec) in zip(cols, metrics.items()):
        with col:
            if isinstance(spec, dict):
                st.metric(
                    label=label,
                    value=spec.get("value", "—"),
                    delta=spec.get("delta"),
                    help=spec.get("help"),
                    border=True,
                )
            elif isinstance(spec, tuple):
                value = spec[0]
                delta = spec[1] if len(spec) > 1 else None
                st.metric(label=label, value=value, delta=delta, border=True)
            else:
                st.metric(label=label, value=spec, border=True)


def _fetched_at(result: dict[str, Any]) -> str | None:
    """When the data behind a result's freshness was fetched: the result's own ``fetched_at``
    (news), or the fetch time of the quote whose freshness it reports (market), else None."""
    data = result.get("data") or {}
    if data.get("fetched_at"):
        return data["fetched_at"]
    for quote in data.get("quotes") or []:
        if quote.get("freshness") == result.get("freshness"):
            return quote.get("fetched_at")
    return None


def render_answer(turn: TurnResult, key: str = "answer") -> None:
    """Render a complete assistant turn: badges, body, citations, disclaimer, and trace. ``key`` must differ
    between the answers on the page."""
    trace = turn.get("trace") or {}
    render_agent_badges(turn.get("agents") or [], route_badge(trace, get_settings().router_mode) if trace.get("router") else None)

    for result in turn.get("results") or []:
        if result.get("freshness"):
            render_freshness_badge(result["freshness"], _fetched_at(result))

    st.markdown(turn.get("answer", ""))
    render_citations(turn.get("citations") or [], key)
    render_disclaimer(turn.get("disclaimer", ""), turn.get("disclaimer_notes"))

    with st.expander("How this was answered", expanded=False):
        router_name = router_label(trace.get("router", "keyword"))
        confidence = trace.get("confidence", 0.0)
        reason = trace.get("reason") or "Routed via ClariFi workflow."
        latency = trace.get("latency_ms", 0)
        in_tok = trace.get("input_tokens", 0)
        out_tok = trace.get("output_tokens", 0)
        cost = trace.get("cost_usd")
        tools = trace.get("tools") or []

        st.markdown(f"**Route reason:** {reason}")
        st.caption(
            f"Routed by: `{router_name}` · Confidence: `{confidence:.0%}` · "
            f"Latency: `{latency} ms` · Tokens: `{in_tok} in / {out_tok} out` · "
            f"Cost: `{format_cost(cost)}`"
        )
        if tools:
            tool_summary = ", ".join(
                f"`{t.get('name', 'tool')}` ({t.get('cache_status', 'n/a')}, {t.get('latency_ms', 0)} ms)"
                for t in tools
            )
            st.markdown(f"**Tools called:** {tool_summary}")
        else:
            st.markdown("**Tools called:** None")
