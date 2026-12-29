"""Helping a rough goal become a complete one: what kind of goal it is, the question that
fits it, and turning what people do know (monthly spending, a home's price) into a target amount.

Plain rules and arithmetic, no LLM. The estimates follow the knowledge-base articles on an emergency fund,
saving for a home and planning for retirement, so Chat and the Knowledge tab agree.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from src.core.config import get_settings

Basis = Literal["monthly", "price"]   # what a target can be worked out from


@dataclass(frozen=True)
class GoalKind:
    label: str                      # also the goal's name if the user doesn't give one
    pattern: str
    ask: str                        # the first question about the amount
    unsure: str                     # when the user can't answer it
    basis: Basis | None = None


_TOTAL = "The exact price can wait. Look up two or three real examples and use a typical one. About how much would that be?"

KINDS: dict[str, GoalKind] = {
    "emergency": GoalKind(
        "Emergency fund", r"emergenc(?:y|ies)|rainy[- ]day",
        "About how much do your essential costs come to each month: housing, food, utilities, transport and "
        "insurance? For example, **$2,400 a month**. I'll work out a target from that. Or tell me the total you "
        "want, for example **$10,000 in total**.",
        "A rough figure is fine. Start with housing and food, usually the biggest parts, then add utilities, "
        "transport, insurance and minimum debt payments. About how much is that **a month**?",
        "monthly"),
    "retirement": GoalKind(
        "Retirement", r"retir(?:e|es|ed|ing|ement)|stop working",
        "How much would you like to spend each month in retirement, on top of Social Security and any pension? "
        "For example, **$2,000 a month**. I'll turn that into a rough target. Or tell me the total you want, "
        "for example **$500,000 in total**.",
        "A best guess is fine, and you can change it later. Start with what you spend in a month now, take off "
        "costs that will have ended by then, such as commuting, and subtract the Social Security you expect. "
        "About how much does that leave **a month**?",
        "monthly"),
    "home": GoalKind(
        "House", r"house|home|condo|apartment|flat|down[- ]payment",
        "How much would you like to save? For example, **$40,000**. If you're not sure, tell me the price of the "
        "kind of home you have in mind, for example **a $300,000 home**, and I'll estimate the down payment and "
        "closing costs.",
        "Look up a few homes like the one you'd want, in the area you'd want. What's a typical price? For example, "
        "**a $300,000 home**. I'll estimate the down payment and closing costs from that.",
        "price"),
    "education": GoalKind(
        "Education", r"college|university|tuition|education|school",
        "About how much would you need in total, for all the years of study you want to cover? For example, "
        "**$60,000**.",
        "Look up the yearly cost at one or two schools, take off any aid you expect, and multiply by the number of "
        "years. About how much does that come to?"),
    "car": GoalKind(
        "Car", r"car|truck|vehicle|motorcycle",
        "About how much would you like to save: the full price, or a down payment? For example, **$15,000**.", _TOTAL),
    "wedding": GoalKind(
        "Wedding", r"wedding|getting married|honeymoon",
        "About how much would you like to save for it in total? For example, **$20,000**.",
        "Start with the biggest parts, usually the venue and food for your number of guests, then add the rest. "
        "About how much does that come to?"),
    "trip": GoalKind(
        "Trip", r"trip|vacation|holiday|travel(?:l?ing)?",
        "About how much would the whole trip cost: travel, places to stay, food and activities? For example, "
        "**$3,000**.", _TOTAL),
}

UNSURE_ANY = (
    "That's fine: we can work it out. What is the goal for? For **retirement**, a **home** or an **emergency fund**, "
    "I can estimate an amount from things you already know. For anything else, a rough total is enough to start."
)
ASK_YEARS_RETIREMENT = "In about how many years would you like to retire? For example, **25 years**."
UNSURE_YEARS = (
    "A rough guess is fine, and you can try others afterwards. Is there a date you'd need the money by? If not, pick a "
    "round number, such as **5 years**, and see whether the monthly amount feels manageable."
)
ASK_SAVINGS = (
    "**Have you already saved anything toward this?** I've assumed $0 so far. Tell me the amount, for example "
    "**$2,000**, and I'll redo the numbers, or say **no**."
)

_NUM = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(k|thousand|grand|m|million)?"
_SCALE = {"k": 1e3, "thousand": 1e3, "grand": 1e3, "m": 1e6, "million": 1e6}
_MONTHLY_RE = re.compile(rf"\$?\s?\b{_NUM}\b(?:\s*dollars?)?\s*(?:(?:a|per|each|every|/)\s*month\b|monthly\b|/\s?mo\b)", re.I)
_SPENDING_RE = re.compile(r"\b(?:spend|spending|live on|living on|retire on|need|expenses?|essentials?|bills|costs?)\b", re.I)
_HOME = r"(?:house|home|condo|apartment|flat)"
_PRICE_RES = (
    re.compile(rf"\$\s?{_NUM}\s+(?:\w+\s+)?{_HOME}\b(?!\s+(?:down|deposit|fund|goal|savings))", re.I),   # a $300k starter home
    re.compile(rf"\b{_HOME}\b.{{0,30}}?\b(?:costs?|costing|priced at|worth|price of|price is|valued at)\s+(?:about |around )?\$?\s?{_NUM}\b", re.I),
)
# "save $500 a month" is what someone puts in, not what they'll need
_PUT_IN_RE = re.compile(r"\b(?:sav(?:e|ing)|put(?:ting)?|contribut(?:e|ing)|set(?:ting)? aside|invest(?:ing)?)\W+(?:\w+\W+){0,3}$", re.I)
_NEW_GOAL_RE = re.compile(r"\b(?:want|would like|like to|need|save|saving for|buy|plan(?:ning)?|instead|what about|how about|goal)\b", re.I)
_ADJUST_RE = re.compile(r"\b(?:make it|make that|change (?:it|that)|instead|what if|what about|how about|rather)\b", re.I)
_ASKS_RE = re.compile(r"^\W*(?:what|who|how|why|when|where|which|is|are|can|could|does|do|tell|explain)\b", re.I)
_SAVED_RE = re.compile(r"\b(?:have|got|saved|already|so far|put (?:aside|away|by)|set aside|in (?:the bank|savings|an? .*account))\b", re.I)
_TOTAL_RE = re.compile(r"\b(?:in total|total|save|target|altogether|down[- ]payment|deposit)\b", re.I)
_NONE_RE = re.compile(r"^\W*(?:no|nope|nah|none|nothing|zero|not yet|not really|not so far|not a thing|i have(?:n't| not)|i don'?t|"
                      r"haven'?t)\b(?!.*\d)", re.I)
_UNSURE_RE = re.compile(r"\b(?:not sure|unsure|no idea|don'?t know|dunno|no clue|idk|not certain|hard to say|can you help|"
                        r"help me (?:decide|figure|work)|what do you (?:think|suggest)|how much (?:should|do|would) (?:i|we))\b", re.I)
_NAME_RE = re.compile(r"[^\W_](?:[^\W_]|[ '\-&])*")


def _amount(number: str, suffix: str | None) -> float:
    return float(number.replace(",", "")) * _SCALE.get((suffix or "").lower(), 1)


def detect_kind(text: str) -> str | None:
    """The kind of goal a message is about: the first one it mentions."""
    found = [(m.start(), kind) for kind, k in KINDS.items() if (m := re.search(rf"\b(?:{k.pattern})\b", text, re.I))]
    return min(found)[1] if found else None


def goal_name(stated: str | None, kind: str | None, max_chars: int) -> str:
    """A short name to save the goal under: the user's own, or the kind's, or "Savings goal"."""
    name = " ".join(str(stated or "").split())
    if name and len(name) <= max_chars and _NAME_RE.fullmatch(name):
        return name[0].upper() + name[1:]
    return KINDS[kind].label if kind else "Savings goal"


def is_out_of_date(working: Mapping[str, Any], before: Iterable[Mapping[str, Any]], after: Iterable[Mapping[str, Any]],
                   max_chars: int) -> bool:
    """Whether the goal Chat is working on was deleted or changed in the profile since the last turn.

    ``before`` and ``after`` are the profile's goals then and now. A goal the profile never had isn't out of
    date, and nor is one just saved from Chat, because the saved numbers are its own."""
    name = goal_name(working.get("name"), working.get("kind"), max_chars).casefold()

    def saved(goals: Iterable[Mapping[str, Any]]) -> tuple[float, float] | None:
        return next(((round(g["target"], 2), round(g["years"], 2)) for g in goals if str(g["name"]).casefold() == name), None)

    now = saved(after)
    own = (round(working.get("target") or 0, 2), round(working.get("years") or 0, 2))
    return now != saved(before) and now != own


def says_none(text: str) -> bool:
    return bool(_NONE_RE.search(text))


def is_unsure(text: str) -> bool:
    return bool(_UNSURE_RE.search(text))


def answers_savings_question(text: str) -> bool:
    """Whether a message can be a reply to ``ASK_SAVINGS``: an amount, a no, or a short "not sure".
    Anything else isn't, so an unrelated message after a finished plan is treated like any other."""
    if says_none(text) or (is_unsure(text) and len(text.split()) <= 8):
        return True
    return bool(re.search(r"\d|\b(?:hundred|thousand|grand)\b", text, re.I)) and not _ASKS_RE.search(text)


def starts_goal(text: str) -> bool:
    """Whether a message that mentions another kind of goal is about starting it ("I also want a car"),
    not just an aside in an answer ("$5,000 from selling my car")."""
    return bool(_NEW_GOAL_RE.search(text))


def is_adjustment(text: str) -> bool:
    """Whether a message changes the goal being discussed ("make it $50,000 in 7 years")."""
    return bool(_ADJUST_RE.search(text))


def means_target(text: str, estimated: bool) -> bool:
    """Whether an amount given when we asked about savings is really a new target. "In total" counts only
    after an estimate, whose note suggests saying that."""
    return is_adjustment(text) or bool(re.search(r"\b(?:save|target)\b", text, re.I)) or (
        estimated and bool(re.search(r"\bin total\b", text, re.I)))


def amount_question(kind: str | None, unsure: bool, default: str) -> str:
    if kind:
        return KINDS[kind].unsure if unsure else KINDS[kind].ask
    return UNSURE_ANY if unsure else default


def monthly_spending(text: str, kind: str | None, asked: bool) -> float | None:
    """Monthly spending a target can be based on. Unless we just asked for it, the message has to say
    it's spending. "Save $500 a month for retirement" never counts."""
    if not kind or KINDS[kind].basis != "monthly":
        return None
    match = _MONTHLY_RE.search(text)
    if not match or _PUT_IN_RE.search(text[:match.start()]) or not (asked or _SPENDING_RE.search(text)):
        return None
    return _amount(*match.groups())


def says_spending(text: str) -> bool:
    return bool(_SPENDING_RE.search(text))


def says_saved(text: str) -> bool:
    """Whether an amount is described as money already put by."""
    return bool(_SAVED_RE.search(text))


def home_price(text: str, kind: str | None) -> float | None:
    """The price of a home, when the message gives one ("a $300,000 home")."""
    if kind != "home":
        return None
    match = next((m for r in _PRICE_RES if (m := r.search(text))), None)
    price = _amount(*match.groups()) if match else 0
    return price if price >= get_settings().goals_home_price_from else None   # less is the amount to save


def read_reply(amount: float, text: str, kind: str | None) -> Basis | None:
    """What a plain amount means as the answer to the kind's question: monthly spending, a home's price, or
    (None) the target itself. The answer always states which was assumed, so the user can correct it."""
    if not kind or _TOTAL_RE.search(text):
        return None
    s = get_settings()
    if kind == "emergency" and amount <= s.goals_emergency_monthly_up_to:
        return "monthly"
    if kind == "retirement" and amount <= s.goals_retirement_monthly_up_to:
        return "monthly"
    if kind == "home" and amount >= s.goals_home_price_from:
        return "price"
    return None


def estimate_target(kind: str, amount: float) -> tuple[float, str]:
    """(target, how it was worked out, in words) from monthly spending or a home's price."""
    s = get_settings()
    if kind == "emergency":
        months = s.goals_emergency_fund_months
        target = amount * months
        return target, (f"**How I got the target:** ${amount:,.0f} a month of essentials × {months} months = **${target:,.0f}**. "
                        "Three to six months is a common guide, and people whose income varies often aim higher. If you meant "
                        f"${amount:,.0f} as the whole fund, say \"${amount:,.0f} in total\".")
    if kind == "retirement":
        target = amount * 12 * s.goals_retirement_multiple
        return target, (f"**How I got the target:** ${amount:,.0f} a month is ${amount * 12:,.0f} a year, × {s.goals_retirement_multiple} "
                        f"= **${target:,.0f}**. This is the \"4% rule\", a rough guide from past U.S. markets, not a promise. It uses "
                        "today's prices, so a goal many years away would need more.")
    down, closing = amount * s.goals_home_down_payment, amount * s.goals_home_closing_costs
    target = down + closing
    return target, (f"**How I got the target:** for a ${amount:,.0f} home, a {s.goals_home_down_payment:.0%} down payment "
                    f"(${down:,.0f}) plus about {s.goals_home_closing_costs:.0%} closing costs (${closing:,.0f}) = **${target:,.0f}**. "
                    "Many people buy with less down, usually paying for mortgage insurance. If you meant "
                    f"${amount:,.0f} as the amount to save, say \"save ${amount:,.0f}\".")
