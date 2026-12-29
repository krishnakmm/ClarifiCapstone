# RAG pipeline

How ClariFi turns its curated articles into cited answers. RAG (retrieval-augmented generation) means finding relevant passages first, then having the LLM answer from them. The work has three stages: the index is built ahead of time, and each question then goes through search and answering.

The numbers below are the defaults in `config.yaml`. [Configuration](configuration.md) lists every `rag.*` setting, and [Design decisions](design-decisions.md) explains the choices.

## 1. Build the index

```
python -m src.rag.ingest            # check, chunk, embed and write the index
python -m src.rag.ingest --check    # check and chunk only: no model, no files written
```

Run it again after changing an article, the glossary, the chunk settings or the embedding model, then restart the app. The app itself only reads the index.

| Step | What happens |
| :--- | :--- |
| **Validate** | Checks each article's header, folder, category and references, and each glossary term. Any failure stops the build, names the file and the problem, and leaves the existing index alone. |
| **Chunk** | Splits articles on `##` headings, then packs paragraphs into chunks of up to 800 characters. Neighboring chunks of a section share up to 120 characters. Each glossary term is one chunk. |
| **Embed** | Turns each chunk into a vector with `all-MiniLM-L6-v2`, which runs locally. The title and section heading are embedded with the text, to give short passages context. The build warns about any chunk too long for the model. |
| **Write** | Normalizes the vectors and saves the two files below in `src/rag/vector_store`. |

- **`index.faiss`** holds one vector per chunk in a flat inner-product index. Because the vectors are normalized, a score is a cosine similarity.
- **`chunks.json`** holds the build settings, plus each chunk's text and citation metadata, in the same order as the vectors.

If a file is missing or unreadable, the two don't match, or the index was built with a different embedding model, the app asks for a rebuild instead of searching.

## 2. Search it

`search` in `src/rag/retriever.py` ranks passages in this order:

1. **Embed the question.** If it joins topics ("Do TIPS or I bonds protect better?"), up to three parts are embedded as well.
2. **Gather candidates.** FAISS finds the 20 closest passages for the question and for each part, within the category or topic if one is given.
3. **Drop weak matches.** Passages scoring under 0.30 are removed. If the whole question has none left, the search returns nothing.
4. **Pick for relevance and variety.** Maximal marginal relevance (MMR) chooses up to 6 passages, at most 2 from one article, and marks down those that repeat ones already picked.
5. **Combine the parts.** The rankings for the question and its parts take turns filling the 6 places.

Optional keyword search (`rag.hybrid`) adds BM25 candidates before step 3 and merges the two rankings by reciprocal rank fusion. It is off because it [measured worse](testing-and-evaluation.md#how-the-search-settings-were-chosen).

## 3. Answer from it

Finance Q&A and Tax Education share this code, `KnowledgeAgent` in `src/agents/finance_qa.py`:

1. **Complete the question.** The router normally passes on a complete question. If it doesn't, the LLM rewrites a follow-up such as "How is it taxed?" using the last 3 exchanges.
2. **Search, widening only if needed.** The agent tries the router's category within its own topic, then the whole topic, then the whole knowledge base. It stops at the first that finds something. A question in parts skips the category.
3. **Prepare the sources.** Passages are grouped and numbered by article. Each is joined with its neighboring passage on either side, within the same section.
4. **Write the answer.** The LLM is told to use only those sources and to cite them as `[1]`, `[2]`.
5. **Clean up and check.** Code removes links and any citation number that wasn't supplied, then renumbers the rest to match the Sources list. It flags an answer that cites nothing or states a figure its sources don't contain, and the user sees a note.

| When this happens | The user gets |
| :--- | :--- |
| Nothing relevant is found | A message saying so, with no LLM call to write an answer |
| The LLM is unavailable | The passages as written, with their sources |
| The index isn't built | The command to build it |
| The embedding model can't load | A message to check the connection and try again |

## Performance

A search takes about 12 ms with the real model, out of a median 6.9 seconds for a whole single-agent answer. Most of the wait is for the LLM ([measurements](testing-and-evaluation.md)).

- **Nothing is indexed during a chat.** The index is built ahead of time, and a search embeds only the question and its parts.
- **The first search is slower.** The embedding model and index load on first use, then stay in memory. The model loads in about 1 second with ONNX, or about 13 with PyTorch (`rag.embedding_backend`). The first run on a computer also downloads it, about 90 MB.
- **Search compares every vector.** This is exact, and fast for the current index of under a thousand chunks. A much larger knowledge base might need an approximate index.
- **More context costs more tokens.** `rag.top_k` and `rag.context_window` set how much text the LLM reads. Rewriting a follow-up (`rag.query_rewrite`) can add one short LLM call.

To see where the time goes, look at the `kb_search` records in `logs/clarifi.jsonl`: `embed_ms` is the embedding, `search_ms` the FAISS search and `latency_ms` the total.

To test the speed, build the index, then run the command below. It fails if the 95th-percentile search time is over 50 ms (`perf.search_p95_ms`).

```
pytest -m "perf and live"           # the real embedding model: no key, no cost
```

## Where the code is

| File | Role |
| :--- | :--- |
| `src/rag/articles.py` | Reads and checks the articles and glossary |
| `src/rag/ingest.py` | Builds the index |
| `src/rag/retriever.py` | Embedding, search and neighboring passages |
| `src/agents/finance_qa.py` | Follow-ups, answers, citations and checks |
| `src/agents/tax.py` | The tax version, with its own topic and rules |

See the [API reference](api-reference.md) for `search`'s arguments and results, and [Testing and evaluation](testing-and-evaluation.md) for measured quality.
