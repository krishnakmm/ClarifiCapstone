# ClariFi in one image: the Streamlit app.
#
#   docker compose up --build          # the app on http://localhost:8501 (see docker-compose.yml)
#   docker build -t clarifi .          # the image alone; then: docker run --env-file .env -p 8501:8501 clarifi
#
# The build stage installs the pinned packages without sentence-transformers and the test tools, so the image has
# no PyTorch and embeds with the model's ONNX export through onnxruntime (rag.embedding_backend: auto picks it).
# It downloads the model and builds the FAISS index, so a container starts with no download and no ingestion.
# The runtime stage copies only those results onto a slim Python 3.12 base and runs as a non-root user.
# No key is ever copied in: .dockerignore excludes .env, and keys arrive when a container starts.

ARG PYTHON_VERSION=3.12

# ------------------------------------------------------------------------------------------------------------------
# Build stage: packages, embedding model, FAISS index
# ------------------------------------------------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf \
    PATH=/opt/venv/bin:$PATH

RUN python -m venv /opt/venv

# sentence-transformers would pull in PyTorch (about 1 GB); the ONNX backend needs only onnxruntime, tokenizers
# and huggingface-hub. pytest, pytest-cov and ruff are for development only.
COPY requirements.txt /build/requirements.txt
RUN grep -vE '^(sentence-transformers|pytest|pytest-cov|ruff)==' /build/requirements.txt > /build/requirements-image.txt \
    && pip install -r /build/requirements-image.txt

# Build the index from the committed knowledge base; this also downloads the model's ONNX export into HF_HOME.
# The first line fails the build if PyTorch got in, or if the ONNX backend's packages are missing.
WORKDIR /build
COPY config.yaml ./
COPY src ./src
RUN python -c "import importlib.util as u; from src.rag.retriever import onnx_available; assert u.find_spec('torch') is None, 'PyTorch is in the image'; assert onnx_available(), 'onnxruntime is missing'" \
    && python -m src.rag.ingest

# ------------------------------------------------------------------------------------------------------------------
# Runtime stage
# ------------------------------------------------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin clarifi

COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/hf /opt/hf

WORKDIR /app
COPY --chown=clarifi:clarifi . .
COPY --from=build --chown=clarifi:clarifi /build/src/rag/vector_store ./src/rag/vector_store
RUN mkdir -p logs && chown clarifi:clarifi logs

USER clarifi

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]

# "python -m streamlit" from /app, so imports start at the repo root and .streamlit/config.toml (the theme) is read.
CMD ["python", "-m", "streamlit", "run", "src/web_app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
