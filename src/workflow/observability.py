"""Observability: LangSmith tracing of each graph run, and the cost of a turn.

Tracing is on only when ``LANGSMITH_API_KEY`` is set in ``.env`` (never a key typed in the app). Without it, or if
LangSmith fails in any way, :func:`tracer` returns ``None`` and the turn runs exactly as it would anyway: nothing is
sent, and nothing waits for LangSmith, which sends in the background.

What a trace holds: only the graph, so it starts after the input guard has removed private numbers and swapped
the user's name for ``{{name}}``, and ends before the real name goes back in. On top of that, :func:`mask` is applied
to every input and output before it leaves: dollar amounts and holdings' quantities become ``[amount]``, and a
private number or the user's real name that got past the guard is removed. While the user's own portfolio is loaded,
no inputs or outputs are sent at all, only the run tree, timings, tokens and metadata.

LangChain's own tracing is switched off when this module is imported (:func:`block_automatic_tracing`), so a
``LANGSMITH_TRACING=true`` in the shell can't send every run unmasked; :func:`traced` lets ClariFi's tracer through.
"""
from __future__ import annotations

import json
import logging
import random
import re
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from functools import lru_cache
from typing import Any

from src.core.base_agent import AMOUNT, NAME_TOKEN, hide_amounts, own_data
from src.core.config import Settings, get_settings
from src.core.logger import log_event
from src.workflow.guards import redact_private

HIDDEN = {"hidden": "the user's own portfolio was loaded, so only metadata is sent"}
MASK_FAILED = {"hidden": "this run couldn't be checked for private details, so it isn't sent"}
RUN_NAME = "ClariFi turn"

# A number under one of these keys is an amount of the user's money, not a public figure such as a price.
_AMOUNT_KEY_RE = re.compile(r"quantity|shares|value|amount|cost|balance|target|monthly|saved|contribution|"
                            r"principal|income|spending|payment|deposit", re.I)


# --------------------------------------------------------------------------- masking


def _plain(obj: Any) -> Any:
    """``obj`` as JSON-safe data, so every string in it can be checked: a message becomes its type and content,
    a model its fields, anything else its text."""
    def default(value: Any) -> Any:
        content = getattr(value, "content", None)
        if isinstance(content, (str, list)):
            return {"type": getattr(value, "type", type(value).__name__), "content": content}
        dump = getattr(value, "model_dump", None)
        if callable(dump):
            return dump()
        if isinstance(value, (set, frozenset, tuple)):
            return list(value)
        return str(value)

    return json.loads(json.dumps(obj, default=default))


def _text(text: str, name: str) -> str:
    text = hide_amounts(redact_private(text)[0])
    if len(name) >= 2:
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", NAME_TOKEN, text, flags=re.I)
    return text


def _walk(value: Any, key: str, name: str) -> Any:
    if isinstance(value, dict):
        return {k: _walk(v, str(k), name) for k, v in value.items()}
    if isinstance(value, list):
        return [_walk(v, key, name) for v in value]
    if isinstance(value, str):
        return _text(value, name)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and _AMOUNT_KEY_RE.search(key):
        return AMOUNT
    return value


def mask(data: Any, name: str = "") -> Any:
    """``data`` as it may be sent to LangSmith: amounts, holdings' quantities, private numbers and ``name`` taken out.
    If it can't be checked, nothing of it is sent."""
    try:
        return _walk(_plain(data), "", name)
    except (TypeError, ValueError, RecursionError) as exc:
        log_event("tracing_mask_failed", level="WARNING", error="tracing_mask_failed", exception=type(exc).__name__)
        return dict(MASK_FAILED)


# --------------------------------------------------------------------------- the tracer


def _send_failed(exc: BaseException) -> None:
    log_event("tracing_send_failed", level="WARNING", error="tracing_send_failed", exception=type(exc).__name__)


@lru_cache(maxsize=16)
def _client(api_key: str, hidden: bool, name: str) -> Any:
    """A LangSmith client that masks what it sends, or sends no inputs and outputs at all (``hidden``). Kept per
    user name, since the masking needs it, so each conversation reuses its own."""
    from langsmith import Client

    # LangSmith's own warnings print part of the key; ClariFi logs a failed send itself, through _send_failed.
    logging.getLogger("langsmith").setLevel(logging.CRITICAL)
    hide: Callable[[dict], dict] = (lambda _: dict(HIDDEN)) if hidden else (lambda data: mask(data, name))
    return Client(api_key=api_key, hide_inputs=hide, hide_outputs=hide, omit_traced_runtime_info=True,
                  tracing_error_callback=_send_failed)


def _errors() -> tuple[type[BaseException], ...]:
    """What setting up a tracer can raise: a missing package, or LangSmith refusing its settings."""
    try:
        from langsmith.utils import LangSmithError
    except ImportError:
        return (ImportError, OSError, ValueError, TypeError)
    return (ImportError, OSError, ValueError, TypeError, LangSmithError)


def tracer(*, source: str, request_id: str, thread_id: str, name: str = "", settings: Settings | None = None,
           chance: Callable[[], float] = random.random) -> tuple[Any, dict[str, Any]] | None:
    """A LangSmith callback for one graph run, with its tags and metadata, or ``None`` when this run isn't traced:
    no ``LANGSMITH_API_KEY``, a run mode not in ``observability.run_modes``, not sampled, or LangSmith can't be set
    up. Call it while the turn's own-data flag is set, so a turn with the user's portfolio sends metadata only."""
    settings = settings or get_settings()
    if not settings.langsmith_api_key or settings.run_mode not in settings.trace_run_modes:
        return None
    if chance() >= settings.trace_sample_rate:
        return None
    hidden = own_data.get()
    try:
        from langchain_core.tracers import LangChainTracer

        handler = LangChainTracer(client=_client(settings.langsmith_api_key, hidden, name),
                                  project_name=settings.langsmith_project)
    except _errors() as exc:
        log_event("tracing_unavailable", level="WARNING", error="tracing_unavailable", exception=type(exc).__name__)
        return None
    metadata = {"request_id": request_id, "thread_id": thread_id, "source": source, "run_mode": settings.run_mode,
                "model": settings.model, "own_portfolio": hidden}
    return handler, {"run_name": RUN_NAME, "tags": ["clarifi", source, settings.run_mode], "metadata": metadata}


def block_automatic_tracing() -> None:
    """Switch off LangChain's own tracing for the whole process. ``LANGSMITH_TRACING=true`` or
    ``LANGCHAIN_TRACING_V2=true`` would otherwise trace every run with LangSmith's default client, which masks
    nothing; ``langsmith.configure`` takes precedence over those variables. Called when this module is imported."""
    try:
        import langsmith

        langsmith.configure(enabled=False)
    except _errors() as exc:
        log_event("tracing_block_failed", level="WARNING", error="tracing_block_failed", exception=type(exc).__name__)


def traced(config: dict[str, Any]) -> AbstractContextManager[Any]:
    """Wrap a graph run with this: when its ``config`` carries ClariFi's tracer, tracing is on for the run (the thread
    that imported this module has it switched off, and LangChain's tracer obeys that), so the masked tracer sends from
    any thread. LangChain adds no tracer of its own beside it. Otherwise this does nothing."""
    from langchain_core.tracers import LangChainTracer

    if any(isinstance(handler, LangChainTracer) for handler in config.get("callbacks", [])):
        import langsmith

        return langsmith.tracing_context(enabled=True)
    return nullcontext()


block_automatic_tracing()


# --------------------------------------------------------------------------- cost


def turn_cost(input_tokens: int, output_tokens: int, settings: Settings | None = None) -> float | None:
    """The turn's cost in USD at ``llm.model``'s price in ``observability.prices_per_million_tokens``, or ``None``
    when that model has no price. An estimate: a turn the Gemini fallback answered is priced as ``llm.model``."""
    settings = settings or get_settings()
    price = settings.token_prices.get(settings.model)
    if price is None:
        return None
    return round((input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000, 6)
