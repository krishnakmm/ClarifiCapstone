"""The Docker files: Dockerfile, .dockerignore and docker-compose.yml.

They're read as text or YAML, so these tests run offline and without Docker. Building and running the image is
checked by hand. What they keep true: secrets never enter the image, everything the app needs does, the image has
no PyTorch or test tools, it runs as a non-root user with a health check, and every variable the app reads reaches
its container.
"""
from __future__ import annotations

import fnmatch
import re

import pytest
import yaml

from src.core.config import REPO_ROOT

DOCKERFILE = REPO_ROOT / "Dockerfile"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"
COMPOSE = REPO_ROOT / "docker-compose.yml"
REQUIREMENTS = REPO_ROOT / "requirements.txt"


def ignore_patterns() -> list[str]:
    return [line.strip() for line in DOCKERIGNORE.read_text("utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def ignored(path: str) -> bool:
    """Whether ``.dockerignore`` keeps ``path`` (relative, forward slashes) out of the build. Enough of Docker's
    rules for these files: patterns match from the context root, a matching parent folder covers what's under it,
    ``**/`` matches at any depth, and a later ``!pattern`` lets a path back in."""
    result = False
    for pattern in ignore_patterns():
        negate = pattern.startswith("!")
        pat = (pattern[1:] if negate else pattern).rstrip("/")
        parts = path.split("/")
        candidates = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
        if pat.startswith("**/"):
            pat = pat[3:]
            candidates += ["/".join(parts[i:j]) for i in range(len(parts)) for j in range(i + 1, len(parts) + 1)]
        if any(fnmatch.fnmatchcase(c, pat) for c in candidates):
            result = not negate
    return result


def stages() -> dict[str, str]:
    """The Dockerfile's build stages by name, each with its instructions (comments dropped)."""
    lines = [line for line in DOCKERFILE.read_text("utf-8").splitlines() if not line.lstrip().startswith("#")]
    found: dict[str, list[str]] = {}
    current = None
    for line in lines:
        match = re.match(r"FROM\s+(\S+)\s+AS\s+(\w+)", line)
        if match:
            current = match.group(2)
            found[current] = [line]
        elif current:
            found[current].append(line)
    return {name: "\n".join(body) for name, body in found.items()}


def variables_the_app_reads() -> set[str]:
    """Every environment variable read anywhere in ``src/``."""
    pattern = re.compile(r"""(?:env_value|getenv|environ\.get)\(\s*["']([A-Z_]+)["']""")
    return {name for path in (REPO_ROOT / "src").rglob("*.py") for name in pattern.findall(path.read_text("utf-8"))}


def image_requirements() -> list[str]:
    """requirements.txt as the build stage filters it, with the Dockerfile's own pattern."""
    pattern = re.search(r"grep -vE '([^']+)'", stages()["build"]).group(1)
    return [line for line in REQUIREMENTS.read_text("utf-8").splitlines() if not re.search(pattern, line)]


# --------------------------------------------------------------------------- .dockerignore


@pytest.mark.parametrize("path", [".env", ".env.backup-20261215-1200", ".env.local", ".streamlit/secrets.toml",
                                  ".venv/Lib/site.py", "src/rag/vector_store/index.faiss", "logs/clarifi.jsonl",
                                  ".git/HEAD", "src/agents/__pycache__/market.cpython-312.pyc", ".claude/settings.json",
                                  "coverage.json", "docs/config-report.html"])
def test_secrets_and_local_files_never_enter_the_image(path):
    assert ignored(path)


@pytest.mark.parametrize("path", [".env.example", "src/web_app/app.py", "config.yaml", ".streamlit/config.toml",
                                  "requirements.txt", "src/data/knowledge_base/glossary.json",
                                  "src/data/sample_portfolios/balanced.csv", "docs/index.html", "README.md",
                                  "ruff.toml"])
def test_what_the_app_needs_goes_in(path):
    assert not ignored(path)


def test_the_ignore_helper_lets_a_later_exception_back_in():
    assert ignored(".env.production") and not ignored(".env.example")


# --------------------------------------------------------------------------- Dockerfile


def test_two_stages_on_a_slim_python_312():
    found = stages()
    assert list(found) == ["build", "runtime"]
    assert all(re.search(r"FROM python:\$\{PYTHON_VERSION\}-slim", body) for body in found.values())
    assert 'ARG PYTHON_VERSION=3.12' in DOCKERFILE.read_text("utf-8")


def test_the_image_has_no_pytorch_and_no_test_tools_but_the_onnx_backend():
    kept = {line.split("==")[0] for line in image_requirements() if "==" in line}
    assert not kept & {"sentence-transformers", "pytest", "pytest-cov", "ruff"}
    assert {"onnxruntime", "tokenizers", "huggingface-hub", "faiss-cpu", "streamlit", "langgraph"} <= kept
    dropped = {line.split("==")[0] for line in REQUIREMENTS.read_text("utf-8").splitlines()
               if "==" in line and line not in image_requirements()}
    assert dropped == {"sentence-transformers", "pytest", "pytest-cov", "ruff"}     # every name the pattern drops still exists
    assert "find_spec('torch') is None" in stages()["build"]                # and the build checks it


def test_the_index_and_model_are_built_into_the_image():
    build, runtime = stages()["build"], stages()["runtime"]
    assert "python -m src.rag.ingest" in build and "HF_HOME=/opt/hf" in build
    assert "COPY --from=build /opt/hf /opt/hf" in runtime
    assert "/build/src/rag/vector_store ./src/rag/vector_store" in runtime
    assert "HF_HUB_OFFLINE=1" in runtime                                    # a container never needs Hugging Face


def test_it_runs_the_app_as_a_non_root_user_with_a_health_check():
    runtime = stages()["runtime"]
    users = re.findall(r"^USER\s+(\S+)", runtime, re.M)
    assert users == ["clarifi"] and "useradd" in runtime
    assert "/_stcore/health" in re.search(r"HEALTHCHECK.*\n.*", runtime).group(0)
    assert "EXPOSE 8501" in runtime
    cmd = re.search(r"^CMD (\[.*\])", runtime, re.M).group(1)
    assert '"-m", "streamlit", "run", "src/web_app/app.py"' in cmd and "--server.port=8501" in cmd


def test_no_secret_is_set_in_the_image():
    text = "\n".join(stages().values())
    names = set(re.findall(r"\b([A-Z][A-Z0-9_]+)=", text))           # every ENV and ARG the image sets
    assert {"HF_HOME", "HF_HUB_OFFLINE", "PYTHON_VERSION"} <= names | {"PYTHON_VERSION"}
    assert not {n for n in names if re.search(r"KEY|TOKEN|SECRET|PASSPHRASE|PASSWORD", n)}
    assert ".env" not in re.sub(r"\.env\.example", "", " ".join(re.findall(r"^COPY .*$", text, re.M)))


# --------------------------------------------------------------------------- docker-compose.yml


def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text("utf-8"))


def test_compose_runs_the_app_only_from_this_image():
    services = compose()["services"]
    assert list(services) == ["app"]
    app = services["app"]
    assert app["build"] == "." and app["ports"] == ["8501:8501"] and app["image"] == "clarifi:latest"
    assert app["volumes"] == ["logs:/app/logs"]


def test_every_variable_the_app_reads_reaches_the_container_and_nothing_else():
    environment = compose()["services"]["app"]["environment"]
    assert set(environment) == variables_the_app_reads()
    assert all(value == f"${{{name}:-}}" for name, value in environment.items())   # from the shell or .env, blank if unset
    assert "LANGSMITH_TRACING" not in environment                                  # never LangChain's own tracing


def test_the_variable_scan_finds_the_keys():
    assert {"OPENAI_API_KEY", "LANGSMITH_API_KEY", "RUN_MODE", "ADMIN_PASSPHRASE"} <= variables_the_app_reads()
