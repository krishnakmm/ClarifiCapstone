"""Build the knowledge-base index offline: curate → chunk → embed → index.

Run from the repo root:

    python -m src.rag.ingest            # check, chunk, embed, and write the index
    python -m src.rag.ingest --check    # check and chunk only: no model, no files written

The articles are read and checked by ``src/rag/articles.py``: one Markdown file per article at
``src/data/knowledge_base/<topic>/<category>/<id>.md``, plus the glossary, ``glossary.json``, one chunk per
term. Any article or term that fails those checks stops the build, naming the file and the problem, and
nothing is written. Articles are split on their ``##`` headings, then on
paragraphs, into chunks of at most ``rag.chunk_size`` characters, neighbouring chunks of a section sharing up
to ``rag.chunk_overlap`` characters. The output goes to ``rag.index_dir`` (see ``src/rag/retriever.py`` for the
format). Printing is this CLI's intended output; everything else logs. Each stage (``ingest.validate``,
``ingest.chunk``, ``ingest.embed``, ``ingest.write_index``) logs ``step_started`` and ``step_finished`` with
its ``duration_ms`` (``log_step``).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.core.config import Settings, get_settings
from src.core.logger import log_event, log_step
from src.rag.articles import Article, GlossaryTerm, load_articles, load_glossary
from src.rag.retriever import CHUNKS_FILE, INDEX_FILE, Embedder, RAGError, resolve, settings_embedder

SOURCE = "ClariFi Knowledge Base"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class IngestError(ValueError):
    """The knowledge base can't be built as it stands. The message names the file and the problem."""


def load_knowledge_base(settings: Settings, kb_dir: Path | None = None) -> list[Article]:
    """Every article, checked. Raises :class:`IngestError` listing every file that fails the checks."""
    articles, problems = load_articles(settings.kb_categories, kb_dir)
    if problems:
        raise IngestError("; ".join(problems))
    if not articles:
        raise IngestError(f"no articles found in {kb_dir or 'src/data/knowledge_base'}")
    return articles


def load_glossary_terms(settings: Settings, kb_dir: Path | None = None,
                        articles: list[Article] | None = None) -> tuple[list[GlossaryTerm], list[str]]:
    """(the glossary's terms, warnings). Raises :class:`IngestError` if any term can't be used, including, when
    ``articles`` is given, a term that lists an article that isn't there."""
    known = {a.id: a.category for a in articles} if articles is not None else None
    terms, problems, warnings = load_glossary(settings.kb_categories, kb_dir, known)
    if problems:
        raise IngestError("; ".join(problems))
    return terms, warnings


def glossary_slug(term: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")


def chunk_glossary(terms: list[GlossaryTerm]) -> list[dict]:
    """One chunk per glossary term."""
    return [{
        "chunk_id": f"glossary:{glossary_slug(t.term)}",
        "article_id": f"glossary:{glossary_slug(t.term)}",
        "title": f"Glossary: {t.term}",
        "topic": t.topic,
        "category": t.category,
        "subcategory": None,
        "section": None,
        "source": SOURCE,
        "references": [],
        "last_reviewed": None,
        "tax_year": None,
        "kind": "glossary",
        "related": list(t.related),
        "articles": list(t.articles),
        "text": f"{t.term}: {t.definition}",
    } for t in terms]


# --------------------------------------------------------------------------- chunking


def _sections(body: str) -> list[tuple[str | None, list[str]]]:
    """``(heading, paragraphs)`` per ``##`` section, the intro first with heading ``None``. The ``#``
    title line is dropped, since every chunk already carries the title."""
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    paragraph: list[str] = []

    def flush():
        if paragraph:
            sections[-1][1].append("\n".join(paragraph).strip())
            paragraph.clear()

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            flush()
            continue
        if stripped.startswith("## "):
            flush()
            sections.append((stripped[3:].strip(), []))
        elif not stripped:
            flush()
        else:
            paragraph.append(line.rstrip())
    flush()
    return [(h, [p for p in ps if p]) for h, ps in sections if any(ps)]


def _pieces(paragraph: str, size: int) -> list[str]:
    """Split a paragraph longer than ``size`` on sentence ends, and a sentence longer than ``size`` on words."""
    if len(paragraph) <= size:
        return [paragraph]
    pieces, current = [], ""
    for sentence in _SENTENCE_END.split(paragraph):
        words = sentence.split() if len(sentence) > size else [sentence]
        for word in words:
            while len(word) > size:   # a single unbroken run longer than a chunk
                if current:
                    pieces.append(current)
                    current = ""
                pieces.append(word[:size])
                word = word[size:]
            joiner = " " if current else ""
            if len(current) + len(joiner) + len(word) <= size:
                current += joiner + word
            else:
                pieces.append(current)
                current = word
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """The last ``overlap`` characters of ``text``, starting at a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1:] if 0 <= space < len(tail) - 1 else tail


def split_text(paragraphs: list[str], size: int, overlap: int) -> list[str]:
    """Pack paragraphs into chunks of at most ``size`` characters, each new chunk starting with up to
    ``overlap`` characters from the end of the previous one."""
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        for piece in _pieces(paragraph, size):
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) <= size:
                current = candidate
                continue
            chunks.append(current)
            carry = _tail(current, overlap)
            # Keep the carried-over text only if the piece still fits after it.
            current = f"{carry}\n\n{piece}" if carry and len(carry) + 2 + len(piece) <= size else piece
    if current:
        chunks.append(current)
    return chunks


def chunk_article(article: Article, size: int, overlap: int) -> list[dict]:
    """The article's chunks, each with the metadata a citation needs."""
    chunks = []
    for heading, paragraphs in _sections(article.body):
        for text in split_text(paragraphs, size, overlap):
            chunks.append({
                "chunk_id": f"{article.id}#{len(chunks) + 1}",
                "article_id": article.id,
                "title": article.title,
                "topic": article.topic,
                "category": article.category,
                "subcategory": article.subcategory,
                "section": heading,
                "source": SOURCE,
                "references": [r.url for r in article.references],
                "last_reviewed": article.last_reviewed.isoformat(),
                "tax_year": article.tax_year,
                "kind": "article",
                "text": text,
            })
    return chunks


def build_chunks(articles: list[Article], settings: Settings) -> list[dict]:
    return [c for a in articles for c in chunk_article(a, settings.chunk_size, settings.chunk_overlap)]


def embedding_text(chunk: dict) -> str:
    """What gets embedded: the title and section give a short passage its context."""
    heading = chunk["title"] if not chunk.get("section") else f"{chunk['title']} — {chunk['section']}"
    return f"{heading}\n{chunk['text']}"


# --------------------------------------------------------------------------- index


def embed_chunks(chunks: list[dict], embedder: Embedder, batch_size: int) -> np.ndarray:
    vectors = np.asarray(embedder.encode([embedding_text(c) for c in chunks], batch_size=batch_size),
                         dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise IngestError(f"the embedder returned {vectors.shape} for {len(chunks)} chunks")
    return vectors


def token_limit_warnings(chunks: list[dict], embedder: Embedder) -> list[str]:
    """A warning for each chunk longer than the embedding model reads (its end would not count toward
    the search). Embedders without ``token_counts`` (the tests' fake one) are not checked."""
    if not (hasattr(embedder, "token_counts") and hasattr(embedder, "max_tokens")):
        return []
    limit = int(embedder.max_tokens)
    counts = embedder.token_counts([embedding_text(c) for c in chunks])
    return [f"{c['chunk_id']}: {n} tokens, over the embedding model's {limit}; lower chunk_size so its end is searched"
            for c, n in zip(chunks, counts) if n > limit]


def write_index(vectors: np.ndarray, chunks: list[dict], manifest: dict, index_dir: Path) -> None:
    """Write ``index.faiss`` and ``chunks.json``, each through a temp file, so a failed build never
    leaves a half-written index behind."""
    import faiss

    vectors = np.ascontiguousarray(vectors, dtype="float32")
    faiss.normalize_L2(vectors)   # the embedder normalizes already; this makes the score a cosine regardless
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    tmp_index, tmp_chunks = index_dir / f"{INDEX_FILE}.tmp", index_dir / f"{CHUNKS_FILE}.tmp"
    faiss.write_index(index, str(tmp_index))
    tmp_chunks.write_text(json.dumps({**manifest, "chunks": chunks}, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp_index, index_dir / INDEX_FILE)
    os.replace(tmp_chunks, index_dir / CHUNKS_FILE)


def ingest(settings: Settings | None = None, embedder: Embedder | None = None, *,
           kb_dir: Path | None = None, index_dir: Path | None = None, check_only: bool = False) -> dict:
    """Check, chunk, and (unless ``check_only``) embed and write the index. Returns a summary."""
    settings = settings or get_settings()
    started = time.perf_counter()
    log_event("ingest_started", check_only=check_only)
    with log_step("ingest.validate") as step:
        articles = load_knowledge_base(settings, kb_dir)
        glossary, warnings = load_glossary_terms(settings, kb_dir, articles)
        step.update(articles=len(articles), glossary_terms=len(glossary), warnings=len(warnings))
    with log_step("ingest.chunk", chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap) as step:
        chunks = build_chunks(articles, settings) + chunk_glossary(glossary)
        step["chunks"] = len(chunks)
    summary: dict = {
        "articles": len(articles),
        "by_topic": dict(Counter(a.topic for a in articles)),
        "by_category": dict(Counter(a.category for a in articles)),
        "glossary_terms": len(glossary),
        "chunks": len(chunks),
        "warnings": list(warnings),
        "index_dir": None,
    }
    if not check_only:
        embedder = embedder or settings_embedder(settings)
        with log_step("ingest.embed", chunks=len(chunks), batch_size=settings.embed_batch_size,
                      backend=getattr(embedder, "backend", "unknown")) as step:
            vectors = embed_chunks(chunks, embedder, settings.embed_batch_size)
            step["dimension"] = int(vectors.shape[1])
            too_long = token_limit_warnings(chunks, embedder)
            step["over_token_limit"] = len(too_long)
        if too_long:
            log_event("chunks_over_token_limit", level=logging.WARNING, chunks=len(too_long))
            summary["warnings"] = summary["warnings"] + too_long
        target = index_dir or resolve(settings.index_dir)
        manifest = {
            "embedding_model": settings.embedding_model,
            "embedding_backend": getattr(embedder, "backend", "unknown"),
            "dimension": int(vectors.shape[1]),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "articles": len(articles),
            "glossary_terms": len(glossary),
            "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        with log_step("ingest.write_index", vectors=len(chunks), index_dir=str(target)):
            write_index(vectors, chunks, manifest, target)
        summary["index_dir"] = str(target)
        summary["embedded_with"] = f"{settings.embedding_model} ({manifest['embedding_backend']})"
    summary["seconds"] = round(time.perf_counter() - started, 1)
    log_event("kb_ingested", articles=summary["articles"], glossary_terms=summary["glossary_terms"],
              chunks=summary["chunks"], check_only=check_only,
              seconds=summary["seconds"])
    return summary


def _report(summary: dict, settings: Settings) -> str:
    lines = [f"{summary['articles']} articles, {summary['glossary_terms']} glossary terms, {summary['chunks']} chunks"]
    for topic, count in summary["by_topic"].items():
        lines.append(f"  {topic}: {count}")
    for category in settings.kb_categories:
        lines.append(f"    {category}: {summary['by_category'].get(category, 0)}")
    lines += [f"warning: {w}" for w in summary["warnings"]]
    lines.append(f"Index written to {summary['index_dir']} in {summary['seconds']}s, embedded with "
                 f"{summary['embedded_with']}" if summary["index_dir"] else "Check only: nothing embedded or written")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ClariFi's knowledge-base index.")
    parser.add_argument("--check", action="store_true", help="check and chunk only; no model, no files written")
    args = parser.parse_args(argv)
    settings = get_settings()
    try:
        summary = ingest(settings, check_only=args.check)
    except (IngestError, RAGError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    print(_report(summary, settings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
