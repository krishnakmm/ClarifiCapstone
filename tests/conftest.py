"""Shared pytest fixtures for ClariFi.

Every test that isn't marked ``live`` runs offline and free:

* API-key environment variables are set to empty strings, and the other settings variables
  (``MODEL_NAME``, ``LOG_LEVEL``, ``CACHE_DURATION_MINUTES``) are unset.
* ``src.core.config.ENV_FILE`` is set to ``None``, so the settings loader ignores ``.env``
  completely: nothing in the real file can change a test's result.
* ``DATA_MODE`` is set to ``mock``, so market and news clients serve committed sample data.
* The settings cache is cleared before and after the test.
* The configuration report (``src.core.config_report``) writes to the test's temp folder, never
  to ``docs/``.
* The log file (``src.core.logger``) is written to the test's temp folder, never to ``logs/``, and
  closed after the test. Outside a test (and in ``live`` tests) it goes to a temp file for the run.
* The shared market-data and news clients are reset, so nothing cached carries between tests.
* Any network access to a host other than this machine is blocked. A blocked attempt raises
  ``NetworkBlockedError`` and is also recorded, and the test fails at teardown even if the code
  under test caught and swallowed the error.

Tests marked ``live`` skip all of this and use the real environment; they're excluded by default
(see ``pytest.ini``) and are run on purpose with ``pytest -m live``.
"""
from __future__ import annotations

import importlib
import ipaddress
import socket
from dataclasses import dataclass, field
from pathlib import Path

import pytest

# Names from .env.example. Tests never read .env itself.
API_KEY_VARS = (
    "OPENAI_API_KEY",
    "ALPHA_VANTAGE_API_KEY",
    "TAVILY_API_KEY",
    "SERPAPI_API_KEY",
    "GOOGLE_API_KEY",
    "ADMIN_PASSPHRASE",
    "LANGSMITH_API_KEY",
)

# Non-secret settings variables, unset so a value in the shell can't change test results.
SETTINGS_VARS = ("MODEL_NAME", "FALLBACK_MODEL_NAME", "LOG_LEVEL", "CACHE_DURATION_MINUTES", "RUN_MODE",
                 "LANGSMITH_PROJECT",
                 # LangChain traces everything by itself when these are set in the shell; tests never trace.
                 "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_API_KEY", "LANGSMITH_ENDPOINT")

_LOCAL_NAMES = {"localhost", "localhost.localdomain", ""}


class NetworkBlockedError(RuntimeError):
    """Raised when an offline test tries to reach a non-local host.

    Deliberately not an ``OSError``: network-error handlers such as ``except OSError`` or
    ``requests.RequestException`` shouldn't quietly treat it as an ordinary outage and fall back.
    """


@dataclass
class NetworkGuard:
    """What the guard blocked during one test. Tests that expect a block can inspect and clear it."""

    attempts: list[str] = field(default_factory=list)

    def clear(self) -> None:
        self.attempts.clear()


def _is_local(host: object) -> bool:
    if isinstance(host, bytes):
        host = host.decode(errors="replace")
    if host is None:
        return True
    if not isinstance(host, str):
        return False
    if host.lower() in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _settings_module():
    """``src.core.config``, or None in a project that doesn't have it (the scratch projects the
    harness tests build)."""
    try:
        return importlib.import_module("src.core.config")
    except ModuleNotFoundError as exc:
        if exc.name in ("src", "src.core", "src.core.config"):
            return None  # any other missing module is a real error
        raise


def _optional_module(name: str):
    """A ``src`` module, or None in a project that doesn't have it."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if name.startswith(exc.name or "\0"):
            return None
        raise


def _clear_settings_cache() -> None:
    config = _settings_module()
    cache_clear = getattr(getattr(config, "get_settings", None), "cache_clear", None)
    if callable(cache_clear):
        cache_clear()


@pytest.fixture(autouse=True, scope="session")
def log_file_outside_repo(tmp_path_factory: pytest.TempPathFactory):
    """For the whole run, ``live`` tests included, log lines written between or outside tests go to a
    temp file, never to the real ``logs/`` folder. Each offline test then gets its own file (below)."""
    logger = _optional_module("src.core.logger")
    if logger is None or not hasattr(logger, "FILE_OVERRIDE"):
        yield
        return
    saved = logger.FILE_OVERRIDE
    logger.FILE_OVERRIDE = tmp_path_factory.mktemp("session-logs") / "clarifi.jsonl"
    yield
    logger.close_log_file()
    logger.FILE_OVERRIDE = saved


@pytest.fixture(autouse=True)
def network_guard(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,  # noqa: C901  (one nested stand-in per network call)
                  tmp_path_factory: pytest.TempPathFactory):
    """Offline, keyless environment for every test not marked ``live``."""
    if request.node.get_closest_marker("live"):
        yield None
        return

    for var in API_KEY_VARS:
        monkeypatch.setenv(var, "")
    for var in SETTINGS_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DATA_MODE", "mock")
    config = _settings_module()
    if config is not None and hasattr(config, "ENV_FILE"):
        monkeypatch.setattr(config, "ENV_FILE", None)
    _clear_settings_cache()
    report = _optional_module("src.core.config_report")
    if report is not None and hasattr(report, "OUTPUT_OVERRIDE"):
        monkeypatch.setattr(report, "OUTPUT_OVERRIDE", tmp_path_factory.mktemp("report") / "config-report.html")
    logger = _optional_module("src.core.logger")
    if logger is not None and hasattr(logger, "FILE_OVERRIDE"):
        monkeypatch.setattr(logger, "FILE_OVERRIDE", tmp_path_factory.mktemp("logs") / "clarifi.jsonl")
    guards = _optional_module("src.workflow.guards")
    if guards is not None and hasattr(guards, "reset_limits"):
        guards.reset_limits()   # tests share conversation names
    market = _optional_module("src.data.market_api")
    if market is not None and hasattr(market, "SAMPLE_QUOTES_PATH"):
        # Tests read a fixed, made-up quotes file, so refreshing the real snapshot never changes them.
        monkeypatch.setattr(market, "SAMPLE_QUOTES_PATH", Path(__file__).resolve().parent / "sample_quotes.json")
        monkeypatch.setattr(market, "SAMPLE_HISTORY_PATH", Path(__file__).resolve().parent / "sample_history.json")
        monkeypatch.setattr(market, "SAMPLE_FUNDAMENTALS_PATH", Path(__file__).resolve().parent / "sample_fundamentals.json")
    if market is not None and hasattr(market, "reset_market_client"):
        market.reset_market_client()   # no cached quotes or API counts carried between tests
    news = _optional_module("src.data.news_api")
    if news is not None and hasattr(news, "NEWS_SNAPSHOT_PATH"):   # no captured headlines, unless a test adds some
        monkeypatch.setattr(news, "NEWS_SNAPSHOT_PATH", Path(__file__).resolve().parent / "no-such-file.json")
    if news is not None and hasattr(news, "reset_news_client"):
        news.reset_news_client()
    if config is not None and hasattr(config, "REPO_ROOT"):
        saved = _optional_module("src.core.saved_answers")
        if saved is not None:   # tests neither read nor write real saved LLM answers
            monkeypatch.setattr(saved, "COMMITTED_DIR", tmp_path_factory.mktemp("saved-committed"))
            monkeypatch.setattr(saved, "LOCAL_DIR", tmp_path_factory.mktemp("saved-local"))

    guard = NetworkGuard()

    def block(what: str) -> None:
        guard.attempts.append(what)
        raise NetworkBlockedError(
            f"Network access blocked in an offline test: {what}. "
            "Fake the call, or mark the test with @pytest.mark.live."
        )

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self, address):
        if self.family == getattr(socket, "AF_UNIX", object()) or _is_local(_host_of(address)):
            return real_connect(self, address)
        return block(f"connect to {address!r}")

    def guarded_connect_ex(self, address):
        if self.family == getattr(socket, "AF_UNIX", object()) or _is_local(_host_of(address)):
            return real_connect_ex(self, address)
        return block(f"connect to {address!r}")

    def guarded_getaddrinfo(host, *args, **kwargs):
        if _is_local(host):
            return real_getaddrinfo(host, *args, **kwargs)
        return block(f"DNS lookup of {host!r}")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    yield guard

    if logger is not None and hasattr(logger, "close_log_file"):
        logger.close_log_file()
    _clear_settings_cache()
    if guard.attempts:
        pytest.fail(
            "This offline test tried to use the network: " + "; ".join(guard.attempts),
            pytrace=False,
        )


def _host_of(address: object) -> object:
    """Host part of a socket address: ``(host, port)`` or ``(host, port, flow, scope)``."""
    if isinstance(address, tuple) and address:
        return address[0]
    return address


# --------------------------------------------------------------------------- knowledge base


@pytest.fixture(scope="session")
def kb_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder of an index of the committed knowledge base, built once per run with the fake embedder
    from ``tests/test_rag.py``: the real articles and FAISS, no model download."""
    from src.core.config import load_settings
    from src.rag import ingest
    from tests.test_rag import FakeEmbedder

    # Session fixtures run before the per-test offline setup, so these settings ignore the shell and .env.
    settings = load_settings(environ={}, env_file=tmp_path_factory.mktemp("no-env") / ".env")
    folder = tmp_path_factory.mktemp("kb-index")
    ingest.ingest(settings, FakeEmbedder(), index_dir=folder)
    return folder


class _OfflineRetriever:
    """Stands in for the app's shared retriever: on first use it builds a real ``Retriever`` over ``kb_index``
    with the fake embedder, so a run that never searches never builds the index."""

    def __init__(self, build):
        self._build, self._retriever = build, None

    def __getattr__(self, name: str):
        if self._retriever is None:
            self._retriever = self._build()
        return getattr(self._retriever, name)


@pytest.fixture(autouse=True)
def offline_retriever(request: pytest.FixtureRequest, network_guard, monkeypatch: pytest.MonkeyPatch):
    """In every test not marked ``live``, the shared retriever (used by Finance Q&A and Tax Education)
    searches the committed articles with the fake embedder, never the real model or the index in
    ``rag.index_dir``. Tests that build their own retriever are unaffected."""
    rag = _optional_module("src.rag.retriever")
    if request.node.get_closest_marker("live") or rag is None or not hasattr(rag, "_default"):
        yield None
        return

    def build():
        from tests.test_rag import FakeEmbedder

        return rag.Retriever(embedder=FakeEmbedder(), index_dir=request.getfixturevalue("kb_index"))

    monkeypatch.setattr(rag, "_default", _OfflineRetriever(build))
    yield
