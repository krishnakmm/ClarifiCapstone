"""Knowledge-base retrieval over the persisted FAISS index.

The running app only ever *reads* the index; ``python -m src.rag.ingest`` builds it offline from the curated
articles in ``src/data/knowledge_base`` (read through ``src/rag/articles.py``). The index lives in
``rag.index_dir`` as two files:

* ``index.faiss``: one normalized all-MiniLM-L6-v2 vector per chunk in a flat inner-product index, so a
  score is the cosine similarity (0 to 1 for related text).
* ``chunks.json``: the build's settings (embedding model, chunk size and overlap, counts) and, in the
  same order as the vectors, every chunk's text and metadata: ``chunk_id``, ``article_id``, ``title``,
  ``topic``, ``category``, ``subcategory``, ``section``, ``source``, ``references``, ``tax_year``, ``kind``
  (``article`` or ``glossary``).
  That metadata is what a citation traces back to (a citation names a specific article, not a
  bare similarity score).

Use :func:`search` (one shared, lazily loaded :class:`Retriever`) and :func:`to_citation`. Every
parameter comes from ``get_settings()``; nothing here is hard-coded.

**How a search ranks**. Meaning search gathers ``rag.candidate_pool`` passages; with
``rag.hybrid`` on, BM25 keyword ranking (``rank-bm25``) gathers as many again and the two rankings are
merged by reciprocal rank fusion (``rag.rrf_k``). Every candidate must still score at least
``rag.min_score`` by meaning, so a keyword match alone never makes an off-topic passage relevant. The
final ``k`` are picked by maximal marginal relevance (``rag.mmr_lambda``: 1 = relevance only), with at
most ``rag.max_per_article`` passages from one article, so the results cover more articles.
A question in parts ("Do TIPS or I bonds protect better?") is also searched part by part, and the rankings take
turns filling the ``k`` places, so one part can't take them all.
:meth:`Retriever.context` joins each result with its neighbouring passages of the same section
(``rag.context_window``) for the LLM.

**Step logs** (``log_step`` in ``src/core/logger.py``). Loading the embedding model (``embedder.load_model``) and
the index (``retriever.load_index``) happen once and log at INFO: ``step_started``, then
``step_finished`` with ``duration_ms``. Each search's two steps, ``retriever.embed_query`` and
``retriever.faiss_search``, log at DEBUG (``LOG_LEVEL=DEBUG``); their times are also in every
``kb_search`` record as ``embed_ms`` and ``search_ms``. A search never logs the question itself.

**Embedding backends** (``rag.embedding_backend``). The model runs
either through sentence-transformers on PyTorch or from its official ONNX export with ``onnxruntime`` and its own
tokenizer, mean-pooled and normalized as sentence-transformers does. Both give the same vectors to within rounding,
so an index built with one can be searched with the other. ``auto`` picks ONNX when ``onnxruntime`` is installed:
it loads in about a second, where importing PyTorch and sentence-transformers takes about 13.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.core.config import REPO_ROOT, Settings, get_settings
from src.core.logger import log_event, log_step
from src.core.state import Citation
from src.rag.articles import TOPICS

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
INGEST_COMMAND = "python -m src.rag.ingest"


class RAGError(RuntimeError):
    """Base class for knowledge-base errors. Messages are safe to show a user."""


class IndexNotBuilt(RAGError):
    """The index files are missing, unreadable, or were built with a different embedding model."""

    def __init__(self, reason: str):
        super().__init__(f"The knowledge-base index isn't ready: {reason}. Build it with: {INGEST_COMMAND}")
        self.reason = reason


class EmbeddingModelUnavailable(RAGError):
    """The sentence-transformers model couldn't be loaded (not installed, or not downloaded and offline)."""


class Embedder(Protocol):
    """Turns texts into L2-normalized float32 vectors, one row per text."""

    model_name: str
    backend: str

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """The real embedder. The model loads on first use; the first load downloads it (~90 MB) once."""

    backend = "sentence-transformers"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                with log_step("embedder.load_model", model=self.model_name, backend=self.backend):
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:   # the package is in requirements.txt; say so if it's missing
                        # Not always a missing package: a broken dependency or a shadowed module raises it too.
                        log_event("embedder_unavailable", level=logging.ERROR, model=self.model_name,
                                  exception=type(exc).__name__, cause=type(exc.__cause__ or exc.__context__).__name__)
                        raise EmbeddingModelUnavailable(
                            "sentence-transformers isn't installed; run pip install -r requirements.txt"
                        ) from exc
                    try:
                        self._model = SentenceTransformer(self.model_name)
                    except (OSError, ValueError) as exc:   # Hugging Face unreachable, or an unknown name
                        # The online check can fail (a timeout, say) even with the model in the local cache:
                        # retry once from the cache alone before giving up.
                        log_event("embedder_cache_fallback", level=logging.WARNING, model=self.model_name,
                                  exception=type(exc).__name__)
                        try:
                            self._model = SentenceTransformer(self.model_name, local_files_only=True)
                        except (OSError, ValueError) as cached_exc:   # not downloaded, or an unknown name
                            log_event("embedder_unavailable", level=logging.ERROR, model=self.model_name,
                                      exception=type(exc).__name__, cache_exception=type(cached_exc).__name__)
                            raise EmbeddingModelUnavailable(
                                f"the embedding model {self.model_name} couldn't be loaded; it downloads once "
                                f"from Hugging Face on first use, so connect to the internet and retry"
                            ) from exc
        return self._model

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        model = self._load()
        vectors = model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")

    @property
    def max_tokens(self) -> int:
        """The most tokens the model reads; it silently drops the rest."""
        return int(self._load().max_seq_length)

    def token_counts(self, texts: list[str]) -> list[int]:
        """Each text's token count, untruncated (special tokens included)."""
        tokenizer = self._load().tokenizer
        return [len(ids) for ids in tokenizer(list(texts), truncation=False)["input_ids"]]


class OnnxEmbedder:
    """The same model run from its ONNX export, without PyTorch: tokenize, run, mean-pool, normalize.

    Downloads ``onnx/model.onnx``, ``tokenizer.json`` and ``sentence_bert_config.json`` (for ``max_seq_length``)
    from the model's Hugging Face repo once, into the usual Hugging Face cache."""

    backend = "onnx"
    MODEL_FILE, TOKENIZER_FILE, CONFIG_FILE = "onnx/model.onnx", "tokenizer.json", "sentence_bert_config.json"

    def __init__(self, model_name: str, threads: int = 0):
        self.model_name = model_name
        self.threads = threads      # rag.onnx_threads; 0 lets onnxruntime pick (one per core)
        self._session = None
        self._tokenizer = None
        self._max_tokens = 256
        self._lock = threading.Lock()

    def _files(self, hf_hub_download, **kwargs) -> tuple[str, str, str]:
        return tuple(hf_hub_download(self.model_name, name, **kwargs)   # type: ignore[return-value]
                     for name in (self.MODEL_FILE, self.TOKENIZER_FILE, self.CONFIG_FILE))

    def _load(self):
        with self._lock:
            if self._session is None:
                with log_step("embedder.load_model", model=self.model_name, backend=self.backend, threads=self.threads):
                    try:
                        import onnxruntime
                        from huggingface_hub import hf_hub_download
                        from tokenizers import Tokenizer
                    except ImportError as exc:
                        log_event("embedder_unavailable", level=logging.ERROR, model=self.model_name,
                                  backend=self.backend, exception=type(exc).__name__)
                        raise EmbeddingModelUnavailable(
                            "onnxruntime isn't installed; run pip install -r requirements.txt"
                        ) from exc
                    try:
                        try:
                            files = self._files(hf_hub_download)
                        except (OSError, ValueError) as exc:   # Hugging Face unreachable: try the local cache alone
                            log_event("embedder_cache_fallback", level=logging.WARNING, model=self.model_name,
                                      backend=self.backend, exception=type(exc).__name__)
                            files = self._files(hf_hub_download, local_files_only=True)
                        model_path, tokenizer_path, config_path = files
                        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
                        tokenizer = Tokenizer.from_file(tokenizer_path)
                        options = onnxruntime.SessionOptions()
                        options.intra_op_num_threads = self.threads
                        session = onnxruntime.InferenceSession(model_path, sess_options=options,
                                                               providers=["CPUExecutionProvider"])
                    except (OSError, ValueError, RuntimeError) as exc:   # not downloaded, unknown repo, or a bad file
                        log_event("embedder_unavailable", level=logging.ERROR, model=self.model_name,
                                  backend=self.backend, exception=type(exc).__name__)
                        raise EmbeddingModelUnavailable(
                            f"the embedding model {self.model_name} couldn't be loaded from its ONNX export; it "
                            f"downloads once from Hugging Face on first use, so connect to the internet and retry"
                        ) from exc
                    self._max_tokens = int(config.get("max_seq_length", 256))
                    tokenizer.enable_truncation(max_length=self._max_tokens)
                    tokenizer.enable_padding()
                    self._tokenizer, self._session = tokenizer, session
        return self._session, self._tokenizer

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        session, tokenizer = self._load()
        wanted = {i.name for i in session.get_inputs()}
        rows = []
        for start in range(0, len(texts), batch_size):
            with self._lock:   # token_counts changes the shared tokenizer's truncation for a moment
                batch = tokenizer.encode_batch(list(texts[start:start + batch_size]))
            feeds = {
                "input_ids": np.array([e.ids for e in batch], dtype="int64"),
                "attention_mask": np.array([e.attention_mask for e in batch], dtype="int64"),
                "token_type_ids": np.array([e.type_ids for e in batch], dtype="int64"),
            }
            hidden = session.run(None, {k: v for k, v in feeds.items() if k in wanted})[0]
            mask = feeds["attention_mask"][..., None].astype("float32")
            pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)   # mean over real tokens
            rows.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
        return np.vstack(rows).astype("float32") if rows else np.zeros((0, 0), dtype="float32")

    @property
    def max_tokens(self) -> int:
        """The most tokens the model reads (``max_seq_length``); it drops the rest."""
        self._load()
        return self._max_tokens

    def token_counts(self, texts: list[str]) -> list[int]:
        """Each text's token count, untruncated (special tokens included)."""
        _, tokenizer = self._load()
        with self._lock:
            tokenizer.no_truncation()
            tokenizer.no_padding()
            try:
                return [len(e.ids) for e in tokenizer.encode_batch(list(texts))]
            finally:
                tokenizer.enable_truncation(max_length=self._max_tokens)
                tokenizer.enable_padding()


def onnx_available() -> bool:
    """Whether the ONNX backend's packages are installed (without importing them)."""
    return all(importlib.util.find_spec(name) is not None for name in ("onnxruntime", "tokenizers", "huggingface_hub"))


@lru_cache(maxsize=4)
def get_embedder(model_name: str, backend: str = "auto", onnx_threads: int = 0) -> Embedder:
    """One embedder per model and backend, shared by ingestion and retrieval (``rag.embedding_backend``): ONNX when
    asked for, or with ``auto`` when ``onnxruntime`` is installed; otherwise sentence-transformers."""
    if backend == "onnx" or (backend == "auto" and onnx_available()):
        return OnnxEmbedder(model_name, onnx_threads)
    return SentenceTransformerEmbedder(model_name)


def settings_embedder(settings: Settings) -> Embedder:
    """The embedder these settings ask for."""
    return get_embedder(settings.embedding_model, settings.embedding_backend, settings.rag_onnx_threads)


def resolve(path: str | Path) -> Path:
    """A settings path, relative to the repo root unless absolute."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


_WORD = re.compile(r"[a-z0-9]+")


def keyword_tokens(text: str) -> list[str]:
    """Lower-case words and numbers, for BM25 ("401(k)" gives "401" and "k")."""
    return _WORD.findall(text.lower())


_PART_BREAK = re.compile(r",?\s+(?:and|or|versus|vs\.?)\s+|[?;]\s+", re.I)
MAX_PARTS = 3   # a long list is searched as a whole after this many


def question_parts(query: str) -> list[str]:
    """The parts of a question that joins topics ("Do TIPS or I bonds protect better?" gives "Do TIPS" and "I bonds
    protect better"), or none when it's all one."""
    parts = [p.strip(" ?.") for p in _PART_BREAK.split(query)]
    parts = [p for p in parts if keyword_tokens(p)]
    return parts[:MAX_PARTS] if len(parts) > 1 else []


def _merge_overlap(left: str, right: str, longest: int = 400) -> str:
    """``left`` + ``right`` without the text neighbouring chunks share (ingestion's chunk overlap)."""
    for size in range(min(len(left), len(right), longest), 19, -1):
        if left.endswith(right[:size]):
            return left + right[size:]
    return left + "\n\n" + right


@dataclass
class _Loaded:
    index: Any                 # faiss.Index
    chunks: list[dict]
    manifest: dict
    vectors: np.ndarray        # every chunk's normalized vector, in index order (for MMR and fusion)
    bm25: Any = None           # rank_bm25.BM25Okapi, built on first hybrid search


class Retriever:
    """Semantic search over one built index. Loads the files on first use, once, thread-safely."""

    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None,
                 index_dir: str | Path | None = None):
        self.settings = settings or get_settings()
        self._embedder = embedder
        self.index_dir = resolve(index_dir if index_dir is not None else self.settings.index_dir)
        self._loaded: _Loaded | None = None
        self._lock = threading.Lock()

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = settings_embedder(self.settings)
        return self._embedder

    # ----------------------------------------------------------------- loading

    def _load(self) -> _Loaded:
        with self._lock:
            if self._loaded is None:
                with log_step("retriever.load_index", index_dir=str(self.index_dir), warn_on=(IndexNotBuilt,)) as step:
                    loaded = self._read()
                    step.update(chunks=len(loaded.chunks), dimension=int(loaded.index.d))
                self._loaded = loaded
        return self._loaded

    def _read(self) -> _Loaded:
        import faiss   # imported here so the app starts quickly and only retrieval pays for it

        index_path, chunks_path = self.index_dir / INDEX_FILE, self.index_dir / CHUNKS_FILE
        if not index_path.is_file() or not chunks_path.is_file():
            raise IndexNotBuilt(f"no index found in {self.index_dir}")
        try:
            manifest = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks = manifest["chunks"]
            built_with = manifest["embedding_model"]
        except (OSError, ValueError, KeyError, TypeError):
            raise IndexNotBuilt(f"{CHUNKS_FILE} is unreadable") from None
        if built_with != self.settings.embedding_model:
            raise IndexNotBuilt(
                f"it was built with {built_with}, but embedding_model is {self.settings.embedding_model}"
            )
        try:
            index = faiss.read_index(str(index_path))
        except RuntimeError:   # faiss reports a bad or truncated file as RuntimeError
            raise IndexNotBuilt(f"{INDEX_FILE} is unreadable") from None
        if index.ntotal != len(chunks):
            raise IndexNotBuilt(f"{INDEX_FILE} has {index.ntotal} vectors but {CHUNKS_FILE} has {len(chunks)} chunks")
        vectors = index.reconstruct_n(0, index.ntotal) if index.ntotal else np.zeros((0, index.d), dtype="float32")
        return _Loaded(index=index, chunks=chunks, manifest={k: v for k, v in manifest.items() if k != "chunks"},
                       vectors=np.asarray(vectors, dtype="float32"))

    def _bm25(self, loaded: _Loaded):
        """The keyword index over every chunk's title, section and text, built once."""
        with self._lock:
            if loaded.bm25 is None:
                from rank_bm25 import BM25Okapi

                with log_step("retriever.build_bm25", chunks=len(loaded.chunks)):
                    corpus = [keyword_tokens(" ".join(filter(None, (c.get("title"), c.get("section"), c["text"]))))
                              for c in loaded.chunks]
                    loaded.bm25 = BM25Okapi(corpus or [[""]])
        return loaded.bm25

    @property
    def manifest(self) -> dict:
        """The build's settings and counts (everything in ``chunks.json`` except the chunks)."""
        return dict(self._load().manifest)

    # ----------------------------------------------------------------- search

    def search(self, query: str, k: int | None = None, category: str | None = None,
               topic: str | None = None) -> list[dict]:
        """The ``k`` best chunks for ``query`` scoring at least ``rag.min_score``, best first.

        ``category``, when given, must be one of ``knowledge_base.categories`` and limits results to it;
        ``topic`` ("Finance Q&A" or "Tax Education") likewise.
        Each result is a copy of the chunk's metadata and text plus ``score`` (cosine similarity) and
        ``rank`` (1 = best). An empty list means nothing relevant was found.

        Raises ``ValueError`` for an empty query, a ``k`` below 1, or an unknown category;
        :class:`IndexNotBuilt` or :class:`EmbeddingModelUnavailable` when retrieval can't run.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        k = self.settings.top_k if k is None else k
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a whole number of 1 or more, got {k!r}")
        if category is not None and category not in self.settings.kb_categories:
            raise ValueError(
                f"unknown category {category!r}; expected one of {', '.join(self.settings.kb_categories)}"
            )
        if topic is not None and topic not in TOPICS.values():
            raise ValueError(f"unknown topic {topic!r}; expected one of {', '.join(TOPICS.values())}")

        started = time.perf_counter()
        loaded = self._load()
        s = self.settings
        with log_step("retriever.embed_query", logging.DEBUG, query_chars=len(query)) as embed_step:
            texts = [query.strip(), *question_parts(query)]
            vectors = np.asarray(self.embedder.encode(texts), dtype="float32").reshape(len(texts), -1)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

        def allowed(i: int) -> bool:
            chunk = loaded.chunks[i]
            return (not category or chunk.get("category") == category) and (not topic or chunk.get("topic") == topic)

        pool = max(s.rag_candidate_pool, k)

        with log_step("retriever.faiss_search", logging.DEBUG, depth=pool) as search_step:
            # A filter searches every vector and filters after: under a thousand chunks, well under a millisecond.
            depth = loaded.index.ntotal if category or topic else min(pool, loaded.index.ntotal)
            ids = loaded.index.search(vectors, depth)[1] if depth else np.empty((len(texts), 0))
            by_meaning = [[int(i) for i in row if i >= 0 and allowed(int(i))][:pool] for row in ids]

        rankings = [self._rank(loaded, *each, allowed, pool, k) for each in zip(texts, vectors, by_meaning, strict=True)]
        # A part can match by chance, so the parts count only when the whole question finds something.
        scored = self._take_turns(loaded, rankings, k) if rankings[0] else {}
        results = [{**loaded.chunks[i], "score": round(score, 4), "rank": n, "chunk_index": i}
                   for n, (i, score) in enumerate(scored.items(), start=1)]
        log_event(
            "kb_search", query_chars=len(query), k=k, category=category, topic=topic, results=len(results),
            top_score=results[0]["score"] if results else None, parts=len(texts) - 1,
            articles=len({r.get("article_id") for r in results}), hybrid=s.rag_hybrid,
            embed_ms=embed_step["duration_ms"], search_ms=search_step["duration_ms"],
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return results

    def _rank(self, loaded: _Loaded, text: str, vector: np.ndarray, by_meaning: list[int],
              allowed: Callable[[int], bool], pool: int, k: int) -> dict[int, float]:
        """The ``k`` best chunks for one text, best first, each with its cosine similarity."""
        s = self.settings
        by_keyword: list[int] = []
        if s.rag_hybrid and loaded.chunks:
            with log_step("retriever.bm25_search", logging.DEBUG) as bm25_step:
                keyword_scores = self._bm25(loaded).get_scores(keyword_tokens(text))
                order = np.argsort(-keyword_scores, kind="stable")
                by_keyword = [int(i) for i in order if keyword_scores[i] > 0 and allowed(int(i))][:pool]
                bm25_step["candidates"] = len(by_keyword)

        cosine = {i: float(loaded.vectors[i] @ vector) for i in dict.fromkeys(by_meaning + by_keyword)}
        relevant = {i for i, c in cosine.items() if c >= s.min_score}
        if s.rag_hybrid:   # reciprocal rank fusion of the two rankings
            fused = dict.fromkeys(relevant, 0.0)
            for ranking in (by_meaning, by_keyword):
                for rank, i in enumerate((i for i in ranking if i in relevant), start=1):
                    fused[i] += 1.0 / (s.rag_rrf_k + rank)
            top = max(fused.values(), default=1.0)
            relevance = {i: f / top for i, f in fused.items()}
        else:
            relevance = {i: cosine[i] for i in relevant}

        return {i: cosine[i] for i in self._diverse(loaded, relevance, k)}

    def _take_turns(self, loaded: _Loaded, rankings: list[dict[int, float]], k: int) -> dict[int, float]:
        """The first ``k`` chunks taking one from each ranking in turn, at most ``rag.max_per_article`` per article."""
        cap = self.settings.rag_max_per_article
        picked: dict[int, float] = {}
        per_article: Counter[str | None] = Counter()
        for i, score in (item for turn in zip_longest(*(r.items() for r in rankings)) for item in turn if item):
            article = loaded.chunks[i].get("article_id")
            if len(picked) < k and i not in picked and not (cap and per_article[article] >= cap):
                picked[i] = score
                per_article[article] += 1
        return picked

    def _diverse(self, loaded: _Loaded, relevance: dict[int, float], k: int) -> list[int]:
        """Up to ``k`` chunk ids by maximal marginal relevance, at most ``rag.max_per_article`` per article."""
        lam, cap = self.settings.rag_mmr_lambda, self.settings.rag_max_per_article
        remaining = sorted(relevance, key=lambda i: (-relevance[i], i))
        picked: list[int] = []
        per_article: dict[str, int] = {}
        while remaining and len(picked) < k:
            best, best_value = None, -np.inf
            for i in remaining:
                if cap and per_article.get(loaded.chunks[i].get("article_id"), 0) >= cap:
                    continue
                overlap = max((float(loaded.vectors[i] @ loaded.vectors[j]) for j in picked), default=0.0)
                value = lam * relevance[i] - (1 - lam) * overlap
                if value > best_value:
                    best, best_value = i, value
            if best is None:   # everything left is from articles at their cap
                break
            picked.append(best)
            remaining.remove(best)
            article = loaded.chunks[best].get("article_id")
            per_article[article] = per_article.get(article, 0) + 1
        return picked

    # ----------------------------------------------------------------- context for the LLM

    def context(self, results: list[dict], window: int | None = None) -> list[dict]:
        """Each result's neighbouring passages (``window`` each side, default ``rag.context_window``) from
        the same article and section, merged into runs: ``[{"section", "text", "chunk_indexes"}]``, in the
        article's order. Pass one article's results; their own text is always included."""
        window = self.settings.rag_context_window if window is None else window
        loaded = self._load()
        wanted: set[int] = set()
        for r in results:
            i = r.get("chunk_index")
            if not isinstance(i, int) or not 0 <= i < len(loaded.chunks):
                continue
            home = loaded.chunks[i]
            for j in range(i - window, i + window + 1):
                if 0 <= j < len(loaded.chunks):
                    c = loaded.chunks[j]
                    if c.get("article_id") == home.get("article_id") and c.get("section") == home.get("section"):
                        wanted.add(j)
        runs: list[dict] = []
        for j in sorted(wanted):
            c = loaded.chunks[j]
            if runs and runs[-1]["chunk_indexes"][-1] == j - 1 and runs[-1]["section"] == c.get("section"):
                runs[-1]["text"] = _merge_overlap(runs[-1]["text"], c["text"])
                runs[-1]["chunk_indexes"].append(j)
            else:
                runs.append({"section": c.get("section"), "text": c["text"], "chunk_indexes": [j]})
        if not runs:   # results without a position (built by hand): their own text
            runs = [{"section": r.get("section"), "text": r["text"], "chunk_indexes": []} for r in results]
        return runs


def to_citation(result: dict) -> Citation:
    """The shared :class:`Citation` for a search result: the curated article's title, source, category and id (for
    a glossary term, the id of the first article that explains it).
    The article's own references stay in the chunk metadata."""
    return {
        "title": result["title"],
        "source": result["source"],
        "category": result.get("category"),
        "url": None,
        "kind": "kb",
        "article_id": (result.get("articles") or [None])[0] if result.get("kind") == "glossary" else result.get("article_id"),
    }


_default: Retriever | None = None
_default_lock = threading.Lock()


def get_retriever() -> Retriever:
    """The app's shared retriever, created on first use with the current settings."""
    global _default
    with _default_lock:
        if _default is None:
            _default = Retriever()
        return _default


def reset() -> None:
    """Forget the shared retriever, so the next search reloads the index (after a rebuild, or in tests)."""
    global _default
    with _default_lock:
        _default = None


def search(query: str, k: int | None = None, category: str | None = None, topic: str | None = None) -> list[dict]:
    """Search the knowledge base with the shared retriever. See :meth:`Retriever.search`."""
    return get_retriever().search(query, k=k, category=category, topic=topic)
