"""Knowledge-base ingestion and retrieval (src/rag/ingest.py, src/rag/retriever.py).

Every test is offline: a small deterministic bag-of-words embedder stands in for all-MiniLM-L6-v2, and indexes
are written to the test's temp folder. Articles are written in this repo's layout and header. The last
section checks the committed knowledge base itself with the same checks the build uses.
"""
from __future__ import annotations

import dataclasses
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from src.core.config import get_settings
from src.rag import ingest, retriever
from src.rag.articles import folder_name
from src.rag.ingest import IngestError
from src.rag.retriever import IndexNotBuilt, Retriever

_STOP = set("a an and are as at be by can do does for from has have how i in is it its my of on or "
            "should that the their this to what when which who why will with you your".split())


class FakeEmbedder:
    """Hashed bag of words: texts that share words score higher. Deterministic (crc32, not hash())."""

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    backend = "fake"
    dim = 512

    def __init__(self):
        self.calls: list[list[str]] = []

    @staticmethod
    def tokens(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words if w not in _STOP]

    def encode(self, texts, batch_size=32):
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for tok in self.tokens(text):
                out[row, zlib.crc32(tok.encode()) % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            out[row] = out[row] / norm if norm else out[row]
        return out


TOPIC_FOLDERS = {"Finance Q&A": "finance-qa", "Tax Education": "tax-education"}

STOCK_BODY = """\
# What Is a Stock?

A stock is a share of ownership in a company. Shareholders own part of the business.

## How shareholders earn money

Stock prices can rise, and some companies pay dividends from profits.
"""


def write_article(root: Path, id_: str = "what-is-a-stock", title: str = "What Is a Stock?",
                  category: str = "Stocks", topic: str = "Finance Q&A", body: str = STOCK_BODY,
                  tax_year: int | None = None, reference: str = "https://www.investor.gov/stocks") -> Path:
    folder = root / TOPIC_FOLDERS[topic] / folder_name(category)
    folder.mkdir(parents=True, exist_ok=True)
    header = {
        "id": id_, "title": title, "topic": topic, "category": category, "subcategory": "Basics",
        "summary": f"About {title.lower()}", "keywords": [id_.replace("-", " ")],
        "references": [{"title": "Source", "publisher": "Investor.gov", "url": reference}],
        "further_reading": [], "last_reviewed": "2026-12-19",
    }
    if tax_year is not None:
        header["tax_year"] = tax_year
    lines = [f"{k}: {json.dumps(v)}" for k, v in header.items() if k != "last_reviewed"]
    path = folder / f"{id_}.md"
    path.write_text("---\n" + "\n".join(lines) + "\nlast_reviewed: 2026-12-19\n---\n\n" + body, encoding="utf-8")
    return path


def settings(**changes):
    return dataclasses.replace(get_settings(), **changes)


BOND_BODY = """\
# What Is a Bond?

A bond is a loan you make to a government or company. The issuer pays interest and returns the loan.

## Bond prices and interest rates

When interest rates rise, the prices of existing bonds fall, because new bonds pay more interest.
"""

IRA_BODY = """\
# Roth IRA Basics

A Roth IRA is a retirement account funded with money that has already been taxed.

## Contribution limit

For 2026 you can contribute up to the yearly limit to a Roth IRA if your income allows it.
"""


@pytest.fixture
def small_kb(tmp_path):
    root = tmp_path / "kb"
    write_article(root)
    write_article(root, "what-is-a-bond", "What Is a Bond?", "Bonds", body=BOND_BODY)
    write_article(root, "roth-ira-basics", "Roth IRA Basics", "Retirement Accounts", "Tax Education",
                  body=IRA_BODY, tax_year=2026)
    return root


@pytest.fixture
def built(small_kb, tmp_path):
    index_dir = tmp_path / "index"
    ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=index_dir)
    return Retriever(settings(), FakeEmbedder(), index_dir)


# --------------------------------------------------------------------------- reading the articles


def test_the_build_stops_on_a_bad_article_naming_it(tmp_path):
    root = tmp_path / "kb"
    write_article(root)
    bad = write_article(root, "broken-one", "Broken", "Bonds", body=BOND_BODY)
    bad.write_text(bad.read_text(encoding="utf-8").replace('"topic": ', '"topix": ', 1).replace("topic: ", "topix: "),
                   encoding="utf-8")
    with pytest.raises(IngestError, match="broken-one.md"):
        ingest.load_knowledge_base(settings(), root)


def test_an_empty_knowledge_base_folder_is_an_error(tmp_path):
    with pytest.raises(IngestError, match="no articles"):
        ingest.load_knowledge_base(settings(), tmp_path)


def test_a_reference_to_a_link_only_site_stops_the_build(tmp_path):
    root = tmp_path / "kb"
    write_article(root, reference="https://www.investopedia.com/terms/s/stock.asp")
    with pytest.raises(IngestError, match="further_reading"):
        ingest.load_knowledge_base(settings(), root)


# --------------------------------------------------------------------------- chunking


def test_metadata_survives_chunking_on_every_chunk(small_kb):
    articles = ingest.load_knowledge_base(settings(), small_kb)
    chunks = ingest.build_chunks(articles, settings())
    ira = [c for c in chunks if c["article_id"] == "roth-ira-basics"]
    assert ira and all(c["topic"] == "Tax Education" and c["category"] == "Retirement Accounts" and c["tax_year"] == 2026
                       and c["source"] == "ClariFi Knowledge Base" and c["references"] for c in ira)
    assert [c["chunk_id"] for c in ira] == [f"roth-ira-basics#{n}" for n in range(1, len(ira) + 1)]
    assert {c["section"] for c in ira} == {None, "Contribution limit"}
    assert all(not c["text"].startswith("# ") for c in chunks)   # the title line is dropped


def test_long_sections_split_within_the_size_with_overlap():
    paragraphs = [" ".join(f"word{i}-{j}" for j in range(30)) for i in range(6)]
    chunks = ingest.split_text(paragraphs, 400, 60)
    assert len(chunks) > 1 and all(len(c) <= 400 for c in chunks)
    assert any(chunks[n].split()[-1] in chunks[n + 1] for n in range(len(chunks) - 1))


def test_a_paragraph_longer_than_a_chunk_splits_on_sentences_then_words():
    paragraph = "Short one. " + "x" * 50 + " " + " ".join(["longword"] * 40) + "."
    pieces = ingest.split_text([paragraph], 60, 0)
    assert all(len(p) <= 60 for p in pieces) and "".join(pieces).replace(" ", "").startswith("Shortone.")


def test_zero_overlap_and_short_text_make_one_chunk():
    assert ingest.split_text(["One short paragraph."], 800, 0) == ["One short paragraph."]


def test_embedding_text_adds_title_and_section_for_context():
    chunk = {"title": "What Is a Bond?", "section": "Bond prices", "text": "Prices fall."}
    assert ingest.embedding_text(chunk) == "What Is a Bond? — Bond prices\nPrices fall."
    assert ingest.embedding_text({**chunk, "section": None}) == "What Is a Bond?\nPrices fall."


# --------------------------------------------------------------------------- building the index


def test_ingest_writes_index_and_chunks_with_build_settings(small_kb, tmp_path):
    summary = ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    manifest = json.loads((tmp_path / "ix" / "chunks.json").read_text(encoding="utf-8"))
    assert (tmp_path / "ix" / "index.faiss").is_file() and summary["articles"] == 3
    assert summary["by_topic"] == {"Finance Q&A": 2, "Tax Education": 1}
    assert manifest["embedding_model"] == FakeEmbedder.model_name and manifest["chunk_size"] == 800
    assert len(manifest["chunks"]) == summary["chunks"] and not list((tmp_path / "ix").glob("*.tmp"))


def test_check_only_embeds_nothing_and_writes_nothing(small_kb, tmp_path):
    embedder = FakeEmbedder()
    summary = ingest.ingest(settings(), embedder, kb_dir=small_kb, index_dir=tmp_path / "ix", check_only=True)
    assert embedder.calls == [] and not (tmp_path / "ix").exists() and summary["index_dir"] is None


def test_an_embedder_returning_the_wrong_shape_is_an_error(small_kb, tmp_path):
    class Broken(FakeEmbedder):
        def encode(self, texts, batch_size=32):
            return np.zeros((1, 4), dtype="float32")

    with pytest.raises(IngestError, match="returned"):
        ingest.ingest(settings(), Broken(), kb_dir=small_kb, index_dir=tmp_path / "ix")


def test_chunks_longer_than_the_model_reads_are_warned_about(small_kb, tmp_path):
    class Counting(FakeEmbedder):
        max_tokens = 5

        def token_counts(self, texts):
            return [len(t.split()) for t in texts]

    summary = ingest.ingest(settings(), Counting(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    assert any("over the embedding model's 5" in w for w in summary["warnings"])


def test_main_check_prints_counts_per_topic_and_category(capsys):
    assert ingest.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "108 articles" in out and "Finance Q&A: 87" in out and "Tax Education: 21" in out
    assert "Check only: nothing embedded or written" in out


def test_main_reports_a_bad_knowledge_base_and_exits_1(monkeypatch, capsys):
    monkeypatch.setattr(ingest, "load_knowledge_base", lambda *a: (_ for _ in ()).throw(IngestError("x.md: bad")))
    assert ingest.main(["--check"]) == 1 and "Ingestion failed: x.md: bad" in capsys.readouterr().err


# --------------------------------------------------------------------------- searching


def test_search_finds_the_matching_article_first(built):
    results = built.search("When interest rates rise what happens to bond prices?")
    assert results[0]["article_id"] == "what-is-a-bond" and results[0]["rank"] == 1
    assert all(0 < r["score"] <= 1 for r in results)


def test_topic_and_category_filters_limit_the_results(built):
    assert {r["topic"] for r in built.search("retirement account taxed money", topic="Tax Education")} == {"Tax Education"}
    assert {r["category"] for r in built.search("shares company", category="Stocks")} == {"Stocks"}
    assert all(r["topic"] == "Finance Q&A" for r in built.search("Roth IRA contribution money", topic="Finance Q&A"))


def test_k_limits_the_number_of_results(built):
    assert len(built.search("bond stock IRA interest", k=1)) == 1


def test_scores_below_min_score_are_dropped(small_kb, tmp_path):
    ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    strict = Retriever(settings(min_score=0.99), FakeEmbedder(), tmp_path / "ix")
    assert strict.search("bond prices") == []


def test_max_per_article_caps_passages_from_one_article(small_kb, tmp_path):
    ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    capped = Retriever(settings(rag_max_per_article=1, min_score=0.0), FakeEmbedder(), tmp_path / "ix")
    ids = [r["article_id"] for r in capped.search("bond interest rates prices loan", k=4)]
    assert len(ids) == len(set(ids))


def test_hybrid_search_still_requires_meaning(small_kb, tmp_path):
    ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    hybrid = Retriever(settings(rag_hybrid=True), FakeEmbedder(), tmp_path / "ix")
    assert hybrid.search("bond prices interest rates")[0]["article_id"] == "what-is-a-bond"
    assert hybrid.search("zebra giraffe") == []


@pytest.mark.parametrize("query, k, category, topic, problem", [
    ("", None, None, None, "non-empty"),
    ("bonds", 0, None, None, "whole number"),
    ("bonds", None, "Crypto", None, "unknown category"),
    ("bonds", None, None, "Cooking", "unknown topic"),
])
def test_invalid_search_arguments_are_rejected(built, query, k, category, topic, problem):
    with pytest.raises(ValueError, match=problem):
        built.search(query, k=k, category=category, topic=topic)


def test_context_joins_neighbouring_passages_of_the_same_section(tmp_path):
    root = tmp_path / "kb"
    long_section = "\n\n".join(" ".join(f"para{i} word{j}" for j in range(40)) for i in range(5))
    write_article(root, body=f"# What Is a Stock?\n\n## Long section\n\n{long_section}\n")
    ingest.ingest(settings(chunk_size=300, chunk_overlap=0), FakeEmbedder(), kb_dir=root, index_dir=tmp_path / "ix")
    r = Retriever(settings(min_score=0.0), FakeEmbedder(), tmp_path / "ix")
    hit = [x for x in r.search("para2 word5", k=1)]
    runs = r.context(hit, window=1)
    assert len(runs) == 1 and len(runs[0]["chunk_indexes"]) >= 2 and runs[0]["section"] == "Long section"


def test_keyword_tokens_and_merge_overlap():
    assert retriever.keyword_tokens("401(k) Plans!") == ["401", "k", "plans"]
    assert retriever._merge_overlap("alpha beta gamma delta epsilon eta", "gamma delta epsilon eta zeta") == \
        "alpha beta gamma delta epsilon eta zeta"
    assert retriever._merge_overlap("one", "two") == "one\n\ntwo"


def test_a_missing_index_gives_a_friendly_message_with_the_command(tmp_path):
    with pytest.raises(IndexNotBuilt, match="python -m src.rag.ingest"):
        Retriever(settings(), FakeEmbedder(), tmp_path / "nothing").search("bonds")


def test_an_index_built_with_another_model_is_refused(small_kb, tmp_path):
    ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    with pytest.raises(IndexNotBuilt, match="built with"):
        Retriever(settings(embedding_model="other/model"), FakeEmbedder(), tmp_path / "ix").search("bonds")


def test_mismatched_index_files_are_refused(small_kb, tmp_path):
    ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    chunks = tmp_path / "ix" / "chunks.json"
    data = json.loads(chunks.read_text(encoding="utf-8"))
    chunks.write_text(json.dumps({**data, "chunks": data["chunks"][:1]}), encoding="utf-8")
    with pytest.raises(IndexNotBuilt, match="vectors"):
        Retriever(settings(), FakeEmbedder(), tmp_path / "ix").search("bonds")
    chunks.write_text("not json", encoding="utf-8")
    with pytest.raises(IndexNotBuilt, match="unreadable"):
        Retriever(settings(), FakeEmbedder(), tmp_path / "ix").search("bonds")


def test_a_search_logs_counts_but_never_the_question(built, capsys):
    built.search("secret question about bonds")
    err = capsys.readouterr().err
    assert '"event": "kb_search"' in err and "secret question" not in err


def test_to_citation_traces_to_the_article():
    cite = retriever.to_citation({"title": "What Is a Bond?", "source": "ClariFi Knowledge Base", "category": "Bonds"})
    assert cite == {"title": "What Is a Bond?", "source": "ClariFi Knowledge Base", "category": "Bonds",
                    "url": None, "kind": "kb", "article_id": None}
    assert retriever.to_citation({"title": "T", "source": "S", "article_id": "what-is-a-bond"})["article_id"] == "what-is-a-bond"
    term = {"title": "Glossary: Bond", "source": "S", "kind": "glossary", "article_id": "glossary:bond"}
    assert retriever.to_citation({**term, "articles": ["what-is-a-bond", "bond-yields"]})["article_id"] == "what-is-a-bond"
    assert retriever.to_citation({**term, "articles": []})["article_id"] is None     # nothing to open


@pytest.mark.parametrize("question, parts", [
    ("Do TIPS or I bonds protect better?", ["Do TIPS", "I bonds protect better"]),
    ("What's a stock, and how is it taxed?", ["What's a stock", "how is it taxed"]),
    ("ETF vs. mutual fund", ["ETF", "mutual fund"]),
    ("What is a bond? What is a stock?", ["What is a bond", "What is a stock"]),
    ("stocks and bonds and cash and gold", ["stocks", "bonds", "cash"]),        # MAX_PARTS
    ("What is an ETF?", []), ("What is the S&P 500 index?", []), ("What is a commodity fund?", []), ("and or", []),
])
def test_question_parts(question, parts):
    assert retriever.question_parts(question) == parts


def test_a_two_part_question_finds_an_article_for_each_part(kb_index):
    embedder = FakeEmbedder()
    r = Retriever(get_settings(), embedder, kb_index)
    question = "How do Roth conversions work, and what is the wash sale rule?"
    results = r.search(question)
    assert {"roth-conversions", "wash-sales"} <= {x["article_id"] for x in results}
    assert [x["rank"] for x in results] == list(range(1, len(results) + 1)) and len(results) == get_settings().top_k
    assert len({x["chunk_index"] for x in results}) == len(results)               # nothing twice
    assert len(embedder.calls) == 1                                               # the parts share one embedding call
    per_article = [x["article_id"] for x in results]
    assert max(map(per_article.count, per_article)) <= get_settings().rag_max_per_article


def test_a_part_alone_never_makes_an_off_topic_question_relevant(built, monkeypatch):
    """The parts count only when the whole question finds something."""
    question = "zebra quokka wombat lemur platypus axolotl narwhal and bonds"
    assert built.search("bonds") and built.search(question) == []


def test_shared_search_uses_the_default_retriever_and_reset_forgets_it(monkeypatch, built):
    monkeypatch.setattr(retriever, "_default", built)
    assert retriever.get_retriever() is built and retriever.search("bond prices")
    retriever.reset()
    assert retriever._default is None


def test_resolve_keeps_absolute_paths_and_anchors_relative_ones(tmp_path):
    assert retriever.resolve(tmp_path) == tmp_path
    assert retriever.resolve("src/rag/vector_store").parts[-3:] == ("src", "rag", "vector_store")


def _events(capsys, name):
    """The JSON log records named ``name`` written to stderr so far."""
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    return [r for r in lines if r["event"] == name]


def test_an_unloadable_embedding_model_is_reported(monkeypatch, capsys):
    import sentence_transformers

    calls = []

    def broken(name, **kwargs):
        calls.append(kwargs)
        raise OSError("offline")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", broken)
    with pytest.raises(retriever.EmbeddingModelUnavailable, match="Hugging Face"):
        retriever.SentenceTransformerEmbedder("x/y").encode(["hi"])
    assert calls == [{}, {"local_files_only": True}]   # online first, then the cache alone
    [failed] = _events(capsys, "embedder_unavailable")
    assert failed["level"] == "ERROR" and failed["model"] == "x/y"
    assert failed["exception"] == "OSError" and failed["cache_exception"] == "OSError"


def test_a_failed_import_logs_its_cause(monkeypatch, capsys):
    """An ImportError isn't always a missing package (a shadowed standard module raised one): its cause is logged."""
    import builtins

    real_import = builtins.__import__

    def failing(name, *args, **kwargs):
        if name == "sentence_transformers":
            try:
                raise AttributeError("module 'profile' has no attribute 'run'")
            except AttributeError as cause:
                raise ImportError("could not import") from cause
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing)
    with pytest.raises(retriever.EmbeddingModelUnavailable, match="isn't installed"):
        retriever.SentenceTransformerEmbedder("x/y").encode(["hi"])
    [failed] = _events(capsys, "embedder_unavailable")
    assert failed["level"] == "ERROR" and failed["exception"] == "ImportError" and failed["cause"] == "AttributeError"


def test_a_failed_online_check_falls_back_to_the_cached_model(monkeypatch, capsys):
    """Hugging Face unreachable (a timeout, say) but the model cached: it loads from the cache."""
    import sentence_transformers

    class Cached:
        max_seq_length = 256

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 3), dtype="float32")

    def online_fails(name, local_files_only=False):
        if not local_files_only:
            raise OSError("timed out")
        return Cached()

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", online_fails)
    embedder = retriever.SentenceTransformerEmbedder("x/y")
    assert embedder.encode(["hi"]).shape == (1, 3) and embedder.max_tokens == 256
    err = capsys.readouterr().err
    records = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
    [fallback] = [r for r in records if r["event"] == "embedder_cache_fallback"]
    assert fallback["level"] == "WARNING" and fallback["model"] == "x/y" and fallback["exception"] == "OSError"
    assert "timed out" not in err   # the exception's type is logged, never its text
    assert not [r for r in records if r["event"] == "embedder_unavailable"]


# --------------------------------------------------------------------------- the committed knowledge base


def test_the_committed_knowledge_base_builds_and_every_chunk_fits():
    articles = ingest.load_knowledge_base(settings())
    chunks = ingest.build_chunks(articles, settings())
    assert len(articles) == 108 and all(len(c["text"]) <= settings().chunk_size for c in chunks)
    tax = [c for c in chunks if c["topic"] == "Tax Education"]
    assert tax and {c["article_id"] for c in chunks} == {a.id for a in articles}


def test_the_shared_test_index_answers_from_the_real_articles():
    results = retriever.search("What is an exchange traded fund ETF?")
    assert results and results[0]["source"] == "ClariFi Knowledge Base"


def test_log_step_records_start_finish_and_failure(capsys):
    from src.core.logger import log_step

    with log_step("demo.step", items=2) as step:
        step["done"] = 2
    with pytest.raises(KeyError), log_step("demo.fail", warn_on=(KeyError,)):
        raise KeyError("x")
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    events = [(r["event"], r["step"], r["level"]) for r in lines if r.get("step", "").startswith("demo")]
    assert events == [("step_started", "demo.step", "INFO"), ("step_finished", "demo.step", "INFO"),
                      ("step_started", "demo.fail", "INFO"), ("step_failed", "demo.fail", "WARNING")]


# --------------------------------------------------------------------------- the glossary

from src.rag.articles import load_glossary  # noqa: E402


def write_glossary(root: Path, terms: list) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "glossary.json").write_text(json.dumps({"source": "ClariFi Knowledge Base", "terms": terms}), encoding="utf-8")


def term(name="Stock", category="Stocks", definition="A share of a company.", related=(), articles=("what-is-a-stock",)):
    return {"term": name, "definition": definition, "category": category, "related": list(related),
            "articles": list(articles)}


KNOWN = {"what-is-a-stock": "Stocks", "what-is-a-bond": "Bonds", "roth-ira-basics": "Retirement Accounts"}


def test_glossary_terms_load_with_their_topic_and_warn_about_unknown_links(tmp_path):
    write_glossary(tmp_path, [term(related=["Dividend", "Nowhere"]), term("Dividend", related=["Stock"]),
                              term("Roth IRA", "Retirement Accounts", "An account funded with taxed money.",
                                   articles=["roth-ira-basics"])])
    terms, problems, warnings = load_glossary(settings().kb_categories, tmp_path)
    assert problems == [] and [t.topic for t in terms] == ["Finance Q&A", "Finance Q&A", "Tax Education"]
    assert warnings == ["glossary.json: 'Stock' links to unknown term 'Nowhere'"]
    assert terms[2].articles == ("roth-ira-basics",)


def test_glossary_terms_checked_against_the_articles(tmp_path):
    """Given the articles, a term must list only articles that exist, and take its first article's category."""
    write_glossary(tmp_path, [
        term(articles=["what-is-a-stock", "what-is-a-bond"]),
        term("Bond", "Bonds", "A loan.", articles=["what-is-a-bond", "gone-article", "also-gone"]),
        term("Coupon", "Stocks", "A bond's interest rate.", articles=["what-is-a-bond"]),
    ])
    terms, problems, _ = load_glossary(settings().kb_categories, tmp_path, KNOWN)
    assert [t.term for t in terms] == ["Stock"] and terms[0].articles == ("what-is-a-stock", "what-is-a-bond")
    assert problems == ["glossary.json: 'Bond' lists unknown article(s): gone-article, also-gone",
                        "glossary.json: 'Coupon' category 'Stocks' isn't its first article's ('Bonds')"]
    # without the articles, only the field's shape is checked
    assert load_glossary(settings().kb_categories, tmp_path)[1] == []


@pytest.mark.parametrize("entries, problem", [
    ([term(), term("stock")], "appears more than once"),
    ([term(category="Crypto")], "isn't in config.yaml"),
    ([term(definition="See https://example.com")], "can't hold a link"),
    ([term(definition="")], "`definition` must be text"),
    ([{"term": "X", "definition": "Y", "category": "Stocks", "related": "Z"}], "list of term names"),
    (["not an object"], "must be an object"),
    ([{"term": "X", "definition": "Y", "category": "Stocks", "related": []}], "`articles` must list"),
    ([term(articles=[])], "`articles` must list"),
    ([term(articles=["ok", 3])], "`articles` must list"),
    ([term(articles=["  "])], "`articles` must list"),
])
def test_a_bad_glossary_term_is_a_problem_naming_it(tmp_path, entries, problem):
    write_glossary(tmp_path, entries)
    _, problems, _ = load_glossary(settings().kb_categories, tmp_path)
    assert problems and problem in problems[-1]


def test_a_missing_or_broken_glossary_file(tmp_path):
    assert load_glossary(settings().kb_categories, tmp_path)[2] == ["glossary.json not found; no glossary terms"]
    (tmp_path / "glossary.json").write_text("{not json", encoding="utf-8")
    assert "not valid JSON" in load_glossary(settings().kb_categories, tmp_path)[1][0]


def test_each_glossary_term_becomes_one_chunk(small_kb, tmp_path):
    write_glossary(small_kb, [term(related=["Dividend"]), term("Dividend")])
    summary = ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    chunks = json.loads((tmp_path / "ix" / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    glossary = [c for c in chunks if c["kind"] == "glossary"]
    assert summary["glossary_terms"] == 2 and len(glossary) == 2
    assert glossary[0]["chunk_id"] == "glossary:stock" and glossary[0]["title"] == "Glossary: Stock"
    assert glossary[0]["text"] == "Stock: A share of a company." and glossary[0]["related"] == ["Dividend"]
    assert glossary[0]["articles"] == ["what-is-a-stock"]
    assert all(c["kind"] == "article" for c in chunks if c not in glossary)


def test_a_bad_glossary_term_stops_the_build(small_kb, tmp_path):
    write_glossary(small_kb, [term(category="Crypto")])
    with pytest.raises(IngestError, match="Crypto"):
        ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    assert not (tmp_path / "ix").exists()


def test_a_glossary_term_naming_a_missing_article_stops_the_build(small_kb, tmp_path):
    write_glossary(small_kb, [term(articles=["what-is-a-stock", "deleted-article"])])
    with pytest.raises(IngestError, match="deleted-article"):
        ingest.ingest(settings(), FakeEmbedder(), kb_dir=small_kb, index_dir=tmp_path / "ix")
    assert not (tmp_path / "ix").exists()


def test_the_shipped_glossary_has_no_undated_tax_figure():
    terms, problems, _ = load_glossary(settings().kb_categories)
    tax = [t for t in terms if t.topic == "Tax Education"]
    assert problems == [] and len(tax) == 24 and not [t.term for t in tax if "$" in t.definition]


# The wording an article uses where it differs from the term's name.
ARTICLE_WORDING = {"Stock exchange": "exchange", "Treasury security": "treasuries", "Portfolio drift": "drift",
                   "Ticker symbol": "ticker"}


def test_the_shipped_glossary_is_in_sync_with_the_articles():
    """Every term links to articles that exist and explain it, and every category has terms."""
    from src.rag.articles import load_articles
    articles = {a.id: a for a in load_articles(settings().kb_categories)[0]}
    terms, problems, warnings = load_glossary(settings().kb_categories,
                                              articles={i: a.category for i, a in articles.items()})
    assert problems == [] and warnings == [] and len(terms) == 165

    def plain(text: str) -> str:
        return " ".join(re.sub(r"[-*]", " ", text.lower()).split())   # "**FDIC** insurance" -> "fdic insurance"

    unexplained = []
    for t in terms:
        text = plain(" ".join(" ".join((articles[i].title, articles[i].body, *articles[i].keywords)) for i in t.articles))
        names = [ARTICLE_WORDING.get(t.term, t.term), *re.findall(r"\((.*?)\)", t.term), re.sub(r"\s*\(.*\)", "", t.term)]
        if not any(plain(n) in text for n in names):
            unexplained.append(t.term)
    assert unexplained == []
    assert {c for c in settings().kb_categories} == {t.category for t in terms}


# --------------------------------------------------------------------------- embedding backends


def test_the_embedding_backend_settings_have_defaults_and_read_config_yaml(tmp_path):
    from src.core.config import load_settings

    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    s = load_settings(environ={}, config_path=path, env_file=None)
    assert (s.embedding_backend, s.rag_onnx_threads) == ("auto", 0)
    path.write_text("rag: {embedding_backend: sentence-transformers, onnx_threads: 2}\n", encoding="utf-8")
    s = load_settings(environ={}, config_path=path, env_file=None)
    assert (s.embedding_backend, s.rag_onnx_threads) == ("sentence-transformers", 2)


def test_get_embedder_picks_the_backend(monkeypatch):
    retriever.get_embedder.cache_clear()
    monkeypatch.setattr(retriever, "onnx_available", lambda: True)
    auto = retriever.get_embedder("x/y")
    assert isinstance(auto, retriever.OnnxEmbedder) and auto.threads == 0
    assert isinstance(retriever.get_embedder("x/y", "sentence-transformers"), retriever.SentenceTransformerEmbedder)
    monkeypatch.setattr(retriever, "onnx_available", lambda: False)
    retriever.get_embedder.cache_clear()
    assert isinstance(retriever.get_embedder("x/y"), retriever.SentenceTransformerEmbedder)   # auto without onnxruntime
    asked = retriever.get_embedder("x/y", "onnx", 3)
    assert isinstance(asked, retriever.OnnxEmbedder) and asked.threads == 3
    chosen = Retriever(settings(embedding_model="x/y", embedding_backend="onnx", rag_onnx_threads=3)).embedder
    assert chosen is asked                                     # the retriever asks for what its settings say
    retriever.get_embedder.cache_clear()


def test_onnx_available_needs_all_three_packages(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "tokenizers" else real(name))
    assert retriever.onnx_available() is False
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert retriever.onnx_available() is True


class _Encoding:
    def __init__(self, ids, length):
        self.ids = ids + [0] * (length - len(ids))
        self.attention_mask = [1] * len(ids) + [0] * (length - len(ids))
        self.type_ids = [0] * length


class _FakeTokenizer:
    """Words are tokens; a word's id is its length. Truncates and pads like the real one."""

    def __init__(self):
        self.truncate, self.pad = None, False

    @classmethod
    def from_file(cls, path):
        return cls()

    def enable_truncation(self, max_length):
        self.truncate = max_length

    def no_truncation(self):
        self.truncate = None

    def enable_padding(self):
        self.pad = True

    def no_padding(self):
        self.pad = False

    def encode_batch(self, texts):
        ids = [[len(word) for word in text.split()] for text in texts]
        if self.truncate:
            ids = [row[:self.truncate] for row in ids]
        length = max(map(len, ids)) if self.pad else 0
        return [_Encoding(row, max(length, len(row))) for row in ids]


class _FakeSession:
    """Each token's hidden state is [its id, 1]; takes no token_type_ids, as some exports don't."""

    def __init__(self, path, sess_options=None, providers=None):
        self.options, self.feeds = sess_options, []

    def get_inputs(self):
        return [type("Input", (), {"name": n})() for n in ("input_ids", "attention_mask")]

    def run(self, outputs, feeds):
        self.feeds.append(set(feeds))
        ids = feeds["input_ids"].astype("float32")
        return [np.stack([ids, np.ones_like(ids)], axis=-1)]


@pytest.fixture
def fake_onnx(monkeypatch, tmp_path):
    """Stand-ins for onnxruntime, tokenizers and huggingface_hub: the real model never loads in tests."""
    import types

    (tmp_path / "sentence_bert_config.json").write_text('{"max_seq_length": 4}', encoding="utf-8")
    calls = []

    def download(repo, filename, **kwargs):
        calls.append(kwargs)
        return str(tmp_path / Path(filename).name)

    options = type("SessionOptions", (), {"intra_op_num_threads": None})
    modules = {"onnxruntime": types.SimpleNamespace(SessionOptions=options, InferenceSession=_FakeSession),
               "tokenizers": types.SimpleNamespace(Tokenizer=_FakeTokenizer),
               "huggingface_hub": types.SimpleNamespace(hf_hub_download=download)}
    for name, module in modules.items():
        monkeypatch.setitem(__import__("sys").modules, name, module)
    return modules, calls


def test_the_onnx_embedder_mean_pools_real_tokens_and_normalizes(fake_onnx):
    embedder = retriever.OnnxEmbedder("x/y", threads=2)
    vectors = embedder.encode(["a bbb", "cc dd eeee ffffff gg"], batch_size=1)
    # "a bbb": tokens 1 and 3, mean [2, 1]. The second keeps 4 tokens (max_seq_length): 2, 2, 4, 6, mean [3.5, 1].
    expected = np.array([[2, 1], [3.5, 1]], dtype="float32")   # padding never counts
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert vectors.dtype == np.float32 and np.allclose(vectors, expected)
    assert np.allclose(embedder.encode(["a bbb", "cc dd eeee ffffff gg"]), vectors)    # one batch, padded: the same
    assert embedder._session.options.intra_op_num_threads == 2
    assert embedder._session.feeds[0] == {"input_ids", "attention_mask"}              # only the inputs it takes
    assert embedder.max_tokens == 4 and embedder.backend == "onnx"
    assert embedder.encode([]).shape == (0, 0)


def test_the_onnx_embedder_counts_tokens_untruncated_then_truncates_again(fake_onnx):
    embedder = retriever.OnnxEmbedder("x/y")
    assert embedder.token_counts(["a b c d e f", "a"]) == [6, 1]
    assert embedder._tokenizer.truncate == 4 and embedder._tokenizer.pad


def test_the_onnx_embedder_falls_back_to_the_local_cache(fake_onnx, capsys):
    modules, calls = fake_onnx
    online = modules["huggingface_hub"].hf_hub_download

    def offline(repo, filename, **kwargs):
        if not kwargs.get("local_files_only"):
            raise OSError("no internet")
        return online(repo, filename, **kwargs)

    modules["huggingface_hub"].hf_hub_download = offline
    assert retriever.OnnxEmbedder("x/y").encode(["a"]).shape == (1, 2)
    assert calls == [{"local_files_only": True}] * 3
    [fallback] = _events(capsys, "embedder_cache_fallback")
    assert fallback["level"] == "WARNING" and fallback["backend"] == "onnx" and fallback["exception"] == "OSError"


def test_an_unloadable_onnx_model_is_reported(fake_onnx, capsys):
    modules, _ = fake_onnx

    def missing(repo, filename, **kwargs):
        raise OSError("not downloaded")

    modules["huggingface_hub"].hf_hub_download = missing
    with pytest.raises(retriever.EmbeddingModelUnavailable, match="ONNX export"):
        retriever.OnnxEmbedder("x/y").encode(["hi"])
    failed = _events(capsys, "embedder_unavailable")[-1]
    assert failed["level"] == "ERROR" and failed["backend"] == "onnx" and failed["model"] == "x/y"


def test_without_onnxruntime_the_onnx_embedder_says_how_to_install_it(monkeypatch, capsys):
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", None)   # import onnxruntime now raises ImportError
    with pytest.raises(retriever.EmbeddingModelUnavailable, match="onnxruntime isn't installed"):
        retriever.OnnxEmbedder("x/y").encode(["hi"])
    assert _events(capsys, "embedder_unavailable")[-1]["exception"] in ("ImportError", "ModuleNotFoundError")


@pytest.mark.live
def test_both_backends_give_the_same_vectors():
    """Downloads the real model's two forms (no API key, no cost) and compares them."""
    model = get_settings().embedding_model
    texts = ["What is an ETF?", "How are dividends taxed?"]
    onnx = retriever.OnnxEmbedder(model).encode(texts)
    torch = retriever.SentenceTransformerEmbedder(model).encode(texts)
    assert np.allclose(onnx, torch, atol=1e-5)
