"""The performance tests' run ends with a table of every measurement. The offline tests use the
shared fixtures in ``tests/conftest.py``: the committed knowledge base indexed with the fake embedder, keyless and
in mock mode, so they time ClariFi's own code (FAISS, the graph, guards, tools), not the model or the network."""
from __future__ import annotations

from tests.perf.perf_utils import RESULTS


def pytest_terminal_summary(terminalreporter):
    if RESULTS:
        terminalreporter.write_sep("-", "performance")
        for result in RESULTS:
            terminalreporter.write_line(result.line())
