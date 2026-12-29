"""The input guard: what happens to a message before any LLM, log or saved conversation sees it.

* ``redact_private`` removes Social Security, card and account numbers for good.
* ``hide_name`` swaps the user's own name for ``{{name}}``; ``restore_name`` puts it back in the finished answer.
* ``too_many`` limits how often a conversation may send messages or press buttons.
* ``safety_check`` looks for signs of self-harm and for harmful requests. It runs last, because it sends the
  text to an outside service.

The safety check has two layers, in this order:

1. **Plain code** spots clear first-person statements about suicide or self-harm. It always runs, so
   these messages get a support reply even offline or when OpenAI can't be reached.
2. **OpenAI's moderation service** (free, and not a chat model) catches other wordings, and hateful,
   sexual, violent or illegal requests. If it's slow or down, the message simply carries on.

The log says only that the check couldn't run, never what was typed or which category matched.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from functools import lru_cache

from src.core.base_agent import NAME_TOKEN
from src.core.config import get_settings
from src.core.logger import log_event

TOO_MANY_ANSWER = "That's a lot of messages in one minute. Please wait a moment, then try again."
PRIVATE_NOTE = ("_I removed a private number from your message before using it. Please don't share Social Security, card or "
                "account numbers here: ClariFi never needs them._")
REMOVED = "[removed]"

# --------------------------------------------------------------------------- how often

_recent: dict[str, deque] = {}
_lock = threading.Lock()


def too_many(thread_id: str, now: float | None = None) -> bool:
    """Whether this conversation has used up its messages for the last minute; counts this one if not."""
    now = time.monotonic() if now is None else now
    with _lock:
        for key in [k for k, v in _recent.items() if now - v[-1] >= 60]:
            del _recent[key]
        times = _recent.get(thread_id) or deque()
        while times and now - times[0] >= 60:
            times.popleft()
        if len(times) >= get_settings().max_messages_per_minute:
            return True
        times.append(now)
        _recent[thread_id] = times
        return False


def reset_limits() -> None:
    with _lock:
        _recent.clear()


# --------------------------------------------------------------------------- private details

_SSN_RE = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
_NAMED_RE = re.compile(   # the words that say what the number is, then the number
    r"(\b(?:ssn|social security(?: number)?|(?:account|acct|routing|card) ?(?:number|no\.?|#))(?: is|:|=)?\s*)"
    r"\d(?:[ -]?\d){5,18}(?!\d)", re.I)
_LONG_RE = re.compile(r"(?<![\d$.,])\d(?:[ -]?\d){12,18}(?![,.]?\d)")


def _is_card(digits: str) -> bool:
    """The Luhn check every card number passes."""
    doubled = [int(c) * (2 if i % 2 else 1) for i, c in enumerate(reversed(digits))]
    return sum(d - 9 if d > 9 else d for d in doubled) % 10 == 0


def redact_private(text: str) -> tuple[str, bool]:
    """(the text without Social Security, card or account numbers, whether any was removed)."""
    new = _SSN_RE.sub(REMOVED, text)
    new = _NAMED_RE.sub(lambda m: m.group(1) + REMOVED, new)
    new = _LONG_RE.sub(lambda m: REMOVED if _is_card(re.sub(r"\D", "", m.group())) else m.group(), new)
    return new, new != text


def hide_name(text: str, name: str) -> str:
    """The user's own name as ``{{name}}`` where they introduce themselves. Only there, because a name can be
    an everyday word ("Will", "Chase")."""
    if not name:
        return text
    return re.sub(rf"(\b(?:i['\u2019]m|i am|my name is|my name['\u2019]s|this is|call me)\s+){re.escape(name)}(?!\w)",
                  lambda m: m.group(1) + NAME_TOKEN, text, flags=re.I)


_TOKEN = r"\{+\s*name\s*\}+"   # also a token the LLM damaged, such as {name}  # noqa: S105


def restore_name(text: str, name: str) -> str:
    """The real name back in place of the token. With no name, the token goes, and so does a comma before it."""
    return re.sub(_TOKEN if name else r",?\s*" + _TOKEN, lambda _: name, text, flags=re.I)


# --------------------------------------------------------------------------- safety check

MODERATION_MODEL = "omni-moderation-latest"

SUPPORT_ANSWER = (
    "I'm really sorry you're dealing with this. Money questions can wait. Your safety, or that of "
    "the person you're worried about, comes first.\n\n"
    "- **In the US:** call or text **988**, or chat at [988lifeline.org](https://988lifeline.org/). "
    "It's free, confidential and open day and night.\n"
    "- **In immediate danger:** call 911, or your local emergency number.\n"
    "- **Outside the US:** your local emergency number or a local crisis line can help.\n\n"
    "If you can, tell someone you trust how you're feeling. I'm an AI that teaches about money, so I'm not "
    "the right help for this, but I'm here whenever you'd like to come back to your finances."
)

DECLINED_ANSWER = (
    "I can't help with that one. I'm here to teach about money and investing, so feel free to ask me "
    "about a concept, a stock or ETF, your portfolio, a savings goal, market news, or taxes."
)

# Names are the SDK's category fields. Plain "harassment" and "violence" are left out on purpose:
# an angry message about a fee, or a question about defense stocks or a war, still deserves an answer.
_SUPPORT = ("self_harm", "self_harm_intent", "self_harm_instructions")
_DECLINED = ("sexual", "sexual_minors", "hate", "hate_threatening", "harassment_threatening",
             "illicit", "illicit_violent", "violence_graphic")

# Narrow on purpose: "does life insurance cover suicide?", "should I take my life savings out?" and
# "am I hurting myself by paying the minimum?" are finance questions. The service covers the rest.
_SELF_HARM = re.compile(
    r"\bkill myself\b|\b(?:want|going|planning|trying) to (?:hurt|harm) myself\b"
    r"|\b(?:end|ending|take|taking) my (?:own )?life\b(?![\s-]+(?:savings?|insurance|assurance|annuity|policy))"
    r"|\bi(?:'m| am| feel)? (?:really |just |so )*suicidal\b"
    r"|\bi (?:(?:just|really) )*(?:want|wanna|wish)(?: to| i could| i would| i were| i was)? (?:just )?(?:die|dead)\b"
    r"|\b(?:don't|dont|do not) want to (?:live|be alive)(?: any ?more)?(?=\s*(?:[.!?,;]|$))"
    r"|\bbetter off dead\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _client(api_key: str, timeout: float):
    from openai import OpenAI   # slow to import, so only when it's needed
    return OpenAI(api_key=api_key, timeout=timeout, max_retries=0)


def safety_check(text: str) -> str | None:
    """The reply to give instead of an answer, or None when the message can carry on. Never raises
    because of the service."""
    if _SELF_HARM.search(text.replace("\u2019", "'")):
        return SUPPORT_ANSWER
    settings = get_settings()
    if not (settings.moderation_enabled and settings.key("openai_api_key")) or settings.run_mode == "offline":
        return None
    try:
        client = _client(settings.key("openai_api_key"), settings.moderation_timeout_seconds)
        found = client.moderations.create(model=MODERATION_MODEL, input=text).results[0].categories
        if any(getattr(found, name, False) for name in _SUPPORT):
            return SUPPORT_ANSWER
        if any(getattr(found, name, False) for name in _DECLINED):
            return DECLINED_ANSWER
    except Exception as exc:   # an extra check that fails must not stop an ordinary question  # noqa: BLE001
        log_event("moderation_unavailable", level="WARNING", exception=type(exc).__name__)
    return None
