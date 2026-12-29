"""Structured logging: one JSON object per line, to stderr and to a log file.

Every record also goes to a rotating JSON-lines file, ``logs/clarifi.jsonl`` by default (``log_file.*``
in ``config.yaml``), so turns and their latencies outlive the process; the Admin view's
Metrics reads it (``src/web_app/metrics.py``). The file holds exactly what stderr gets, already scrubbed.

Use :func:`log_turn` once per turn with the turn's fields, :func:`log_event` for anything else,
and :func:`get_logger` for ordinary ``logger.info("...")`` calls, which come out as JSON too.

Rule 8 says never log API keys, full prompts, or portfolio holdings, so every record is scrubbed
before it's written:

* fields with a sensitive *name* (``*api_key*``, ``*secret*``, ``*password*``, ``prompt``,
  ``messages``, ``holdings``) are replaced with ``"[REDACTED]"``, at any depth;
* any configured API key *value* is replaced with ``"[REDACTED]"`` wherever it appears in text;
* exceptions are logged by type only, never their message or traceback, which can carry data.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

ROOT_LOGGER = "clarifi"
REDACTED = "[REDACTED]"

_SENSITIVE_SUBSTRINGS = ("api_key", "apikey", "secret", "password")
_SENSITIVE_NAMES = {"prompt", "prompts", "messages", "holdings", "authorization"}
_KEY_ENV_VARS = ("OPENAI_API_KEY", "ALPHA_VANTAGE_API_KEY", "TAVILY_API_KEY", "SERPAPI_API_KEY", "GOOGLE_API_KEY",
                 "LANGSMITH_API_KEY")
_MIN_SECRET_LEN = 6   # don't "redact" trivially short strings that would mangle ordinary text

# When set, the log file goes here instead of ``log_file.path`` (tests point it at a temp folder).
# ``log_file.enabled: false`` still turns the file off.
FILE_OVERRIDE: Path | None = None


def _secret_values() -> list[str]:
    values = {os.environ.get(var, "") for var in _KEY_ENV_VARS}
    try:
        from src.core.config import get_settings

        values.update(get_settings().secret_values())
    except Exception:   # bad config must never stop logging; env values are still redacted  # noqa: BLE001, S110
        pass
    # Longest first, so a key that contains another is replaced whole.
    return sorted((v for v in values if len(v) >= _MIN_SECRET_LEN), key=len, reverse=True)


def _is_sensitive(name: str) -> bool:
    lowered = name.lower()
    return lowered in _SENSITIVE_NAMES or any(s in lowered for s in _SENSITIVE_SUBSTRINGS)


def redact(value: Any, secrets: list[str] | None = None) -> Any:
    """Return a copy of ``value`` with sensitive fields and secret values replaced."""
    secrets = _secret_values() if secrets is None else secrets
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, REDACTED)
        return value
    if isinstance(value, Mapping):
        return {
            str(k): REDACTED if _is_sensitive(str(k)) else redact(v, secrets) for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [redact(v, secrets) for v in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact(str(value), secrets)


class JsonFormatter(logging.Formatter):
    """Formats a record as one line of JSON: ``ts``, ``level``, ``event``, then the fields."""

    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "fields", None)
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
        }
        if isinstance(fields, Mapping):
            payload["event"] = record.getMessage()
            payload.update(fields)
        else:
            payload["event"] = "log"
            payload["logger"] = record.name
            payload["message"] = record.getMessage()
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = record.exc_info[0].__name__
        return json.dumps(redact(payload), ensure_ascii=False, default=str)


class _StderrHandler(logging.Handler):
    """Writes to whatever ``sys.stderr`` is *now* (so pytest's capture and Streamlit both work)."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stderr.write(self.format(record) + "\n")
            sys.stderr.flush()
        except Exception:  # noqa: BLE001  (logging must never raise)
            self.handleError(record)


def log_file_target() -> tuple[Path, int, int] | None:
    """``(path, max_bytes, backups)`` for the log file, or None when it's off or the settings are bad."""
    try:
        from src.core.config import REPO_ROOT, get_settings

        settings = get_settings()
    except (ImportError, ValueError):   # no config module, or a ConfigError: log to stderr only
        return None
    if not settings.log_file_enabled:
        return None
    path = Path(FILE_OVERRIDE) if FILE_OVERRIDE is not None else Path(settings.log_file_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path, settings.log_file_max_kb * 1024, settings.log_file_backups


def log_file_paths() -> list[Path]:
    """The log file and its rotated copies that exist, oldest first (``.N`` … ``.1``, then the file)."""
    target = log_file_target()
    if target is None:
        return []
    path, _, backups = target
    candidates = [path.with_name(f"{path.name}.{i}") for i in range(backups, 0, -1)] + [path]
    return [p for p in candidates if p.is_file()]


class _JsonLinesFileHandler(logging.Handler):
    """Appends each record to the configured log file, rotating by size.

    The target is looked up on every record, so a settings change (or a test's temp path) takes
    effect without restarting. If the folder can't be created, one warning goes to stderr and the
    file is skipped until the target changes; logging to stderr carries on either way.
    """

    def __init__(self) -> None:
        super().__init__()
        self._target: tuple[Path, int, int] | None = None
        self._inner: RotatingFileHandler | None = None

    def emit(self, record: logging.LogRecord) -> None:
        target = log_file_target()
        if target != self._target:
            self._open(target)
        if self._inner is not None:
            self._inner.emit(record)   # it reports its own write errors through handleError

    def _open(self, target: tuple[Path, int, int] | None) -> None:
        self.close_file()
        self._target = target
        if target is None:
            return
        path, max_bytes, backups = target
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            sys.stderr.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "level": "WARNING",
                "event": "log_file_unavailable", "exception": type(exc).__name__}) + "\n")
            return
        inner = RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backups, encoding="utf-8", delay=True)
        inner.setFormatter(self.formatter)
        self._inner = inner

    def close_file(self) -> None:
        if self._inner is not None:
            self._inner.close()
            self._inner = None
        self._target = None

    def close(self) -> None:
        self.close_file()
        super().close()


def close_log_file() -> None:
    """Close the open log file (it reopens on the next record). Tests call this so temp folders can go."""
    for handler in logging.getLogger(ROOT_LOGGER).handlers:
        if isinstance(handler, _JsonLinesFileHandler):
            handler.acquire()
            try:
                handler.close_file()
            finally:
                handler.release()


def _configure_root() -> logging.Logger:
    root = logging.getLogger(ROOT_LOGGER)
    if not any(isinstance(h, _StderrHandler) for h in root.handlers):
        handler = _StderrHandler()
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
        root.propagate = False
    if not any(isinstance(h, _JsonLinesFileHandler) for h in root.handlers):
        file_handler = _JsonLinesFileHandler()
        file_handler.setFormatter(JsonFormatter())
        root.addHandler(file_handler)
        try:
            from src.core.config import get_settings

            root.setLevel(get_settings().log_level)
        except Exception:  # noqa: BLE001  (bad config must never stop logging)
            root.setLevel(logging.INFO)
    return root


def get_logger(name: str | None = None) -> logging.Logger:
    """A logger under ``clarifi`` that writes JSON lines to stderr."""
    root = _configure_root()
    if not name or name == ROOT_LOGGER:
        return root
    return logging.getLogger(name if name.startswith(ROOT_LOGGER + ".") else f"{ROOT_LOGGER}.{name}")


def log_event(event: str, level: int | str = logging.INFO, logger: str | None = None, **fields: Any) -> None:
    """Write one structured record: ``{"ts", "level", "event", **fields}``."""
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())
    get_logger(logger).log(level, event, extra={"fields": fields})


@contextmanager
def log_step(step: str, level: int | str = logging.INFO, logger: str | None = None, *,
             warn_on: tuple[type[BaseException], ...] = (), **fields: Any) -> Iterator[dict[str, Any]]:
    """Log one step of work as it starts and when it ends, with how long it took.

    Writes ``step_started`` (``step`` plus ``fields``) on entry, then ``step_finished`` with ``duration_ms``
    on success, or ``step_failed`` at ERROR with ``duration_ms`` and the exception's type (never its message)
    before the exception carries on; exception types in ``warn_on`` (an expected, handled state such as an
    index not built yet) log at WARNING instead. The block can add result fields, such as counts, to the
    finishing record through the dict it gets::

        with log_step("ingest.chunk", articles=105) as step:
            chunks = build_chunks(articles, settings)
            step["chunks"] = len(chunks)

    ``duration_ms`` stays in that dict afterwards. Use INFO for steps that run once or in a batch, DEBUG for
    steps inside every request.
    """
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())
    log_event("step_started", level, logger, step=step, **fields)
    result: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        yield result
    except BaseException as exc:
        result["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
        log_event("step_failed", logging.WARNING if isinstance(exc, warn_on) else logging.ERROR, logger,
                  step=step, **fields, duration_ms=result["duration_ms"], exception=type(exc).__name__)
        raise
    result["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
    log_event("step_finished", level, logger, step=step, **{**fields, **result})


def log_turn(**fields: Any) -> None:
    """Write the per-turn record (request_id, thread_id, agents, confidence, router,
    tools, latency_ms, input_tokens, output_tokens, errors)."""
    log_event("turn", **fields)
