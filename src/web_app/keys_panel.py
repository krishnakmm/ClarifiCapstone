"""The sidebar's key panel: a visitor can type their own API keys, used for this browser
session only.

The keys live in ``st.session_state`` and nowhere else. At the start of every script run :func:`use_session_keys`
puts them in ``src.core.config.session_keys``, a context variable the four clients that send a key read through
``Settings.key``. They are never written to ``os.environ`` (one Streamlit process serves every visitor, so that
would share them), to disk, or to the logs (``secret_values`` redacts them like ``.env``'s keys), and the panel
never shows one again: only whether this session, ``.env`` or neither supplies each.
"""
from __future__ import annotations

from types import MappingProxyType

import streamlit as st

from src.core.config import SESSION_KEY_FIELDS, Settings, session_keys

STATE_KEY = "session_keys"
MAX_KEY_CHARS = 300
# Field name → (label, what ClariFi uses it for).
KEY_LABELS = {
    "openai_api_key": ("OpenAI", "answers, explanations and the safety check"),
    "google_api_key": ("Google Gemini", "the fallback when OpenAI is down; never sees your own holdings"),
    "alpha_vantage_api_key": ("Alpha Vantage", "live quotes"),
    "tavily_api_key": ("Tavily", "live news"),
}
assert tuple(KEY_LABELS) == SESSION_KEY_FIELDS  # noqa: S101  (a developer check, run once at import)


def clean_key(text: str | None) -> str | None:
    """A typed key with surrounding spaces removed; ``None`` when blank. Raises ``ValueError`` for text that can't
    be a key (too long, or spaces or control characters inside). The message never repeats the key."""
    value = (text or "").strip()
    if not value:
        return None
    if len(value) > MAX_KEY_CHARS:
        raise ValueError(f"is longer than {MAX_KEY_CHARS} characters")
    if any(ch.isspace() or not ch.isprintable() for ch in value):
        raise ValueError("has spaces or hidden characters in it")
    return value


def key_source(name: str, typed: dict[str, str], settings: Settings) -> str:
    """Where this session's key comes from: ``session``, ``app`` (``.env``) or ``none``."""
    return "session" if typed.get(name) else "app" if getattr(settings, name) else "none"


SOURCE_TEXT = {"session": ":green[your key, this session]", "app": "the app's key", "none": ":orange[not set]"}


def use_session_keys() -> None:
    """Make this session's typed keys the ones the clients use for this script run. Called first in every run, so
    one visitor's keys never carry over to another's."""
    session_keys.set(MappingProxyType(dict(st.session_state.get(STATE_KEY) or {})))


def _forget() -> None:
    st.session_state.pop(STATE_KEY, None)


def render_keys_panel(settings: Settings) -> None:
    typed: dict[str, str] = st.session_state.get(STATE_KEY) or {}
    with st.expander(":material/key: Your API keys", expanded=False):   # the same look as the Admin box below
        st.caption("Optional. A key you enter is used only in this browser session, until you close the tab or "
                   "choose **Forget my keys**. It's never saved, logged or shown again.")
        if settings.run_mode == "offline":
            st.caption(":orange[The app is in offline mode, so it calls no service, whatever keys are set.]")
        st.markdown("\n".join(f"- **{label}** ({use}): {SOURCE_TEXT[key_source(name, typed, settings)]}"
                              for name, (label, use) in KEY_LABELS.items()))
        with st.form("session_keys_form", clear_on_submit=True, border=False):
            entered = {name: st.text_input(label, type="password", key=f"session_key_{name}", autocomplete="off",
                                           placeholder="Leave blank to keep as it is")
                       for name, (label, _) in KEY_LABELS.items()}
            submitted = st.form_submit_button("Use these keys", icon=":material/check:", width="stretch")
        if submitted:
            kept, problems = dict(typed), []
            for name, text in entered.items():
                try:
                    value = clean_key(text)
                except ValueError as exc:
                    problems.append(f"The {KEY_LABELS[name][0]} key {exc}.")
                    continue
                if value:
                    kept[name] = value
            if problems:
                st.error(" ".join(problems) + " Nothing was changed.", icon=":material/error:")
            elif kept != typed:
                st.session_state[STATE_KEY] = kept
                st.rerun()
        if typed:
            st.button("Forget my keys", icon=":material/delete:", key="session_keys_forget", on_click=_forget,
                      width="stretch")
