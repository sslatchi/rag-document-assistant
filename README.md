# RAG Document Assistant

[![CI](https://github.com/sslatchi/rag-document-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/sslatchi/rag-document-assistant/actions/workflows/ci.yml)

Ask questions about a set of documents and get answers that cite their sources. Retrieval combines **BM25** keyword search with **LSA** dense vectors, fused with **reciprocal rank fusion**. An LLM writes the answer from the retrieved passages, and every citation is checked against the sources it was given.

Built with **Python**, **FastAPI**, **NumPy** and the **Anthropic API**. The retrievers are written from scratch, so the whole pipeline is visible and testable.

![The web UI answering a question with numbered citations](docs/screenshot.png)

The sample corpus is the READMEs of my other projects, so out of the box you can ask things like "How are failed jobs retried?" or "Which sanitizers run in CI?".

## How it works

```
 document ──► chunk (paragraph-aware, keeps code blocks whole, overlapping windows)
                │
                ├──► BM25 index    (keywords: rare words count more, long chunks penalized)
                └──► LSA vectors   (TF-IDF reduced by SVD: related words land close together)

 question ──► both retrievers ──► reciprocal rank fusion ──► top k chunks
                                                                 │
                     numbered sources + question ──► LLM ──► answer with [1] [2] citations
                                                                 │
                                  citation check: drop numbers that match no source,
                                  flag answers that cite nothing
```

- **Chunking** splits on paragraphs and headings, never inside a fenced code block. Long paragraphs are packed line by line into overlapping windows, so nothing on a boundary is lost. Each chunk keeps its heading, which is indexed with the text and shown in citations.
- **BM25** is the standard Okapi formula (k1 = 1.5, b = 0.75) with a non-negative IDF.
- **LSA** builds sublinear TF-IDF vectors and reduces them with a truncated SVD, so a question can match a passage that uses related words rather than the same ones. It needs no API key or model download.
- **Reciprocal rank fusion** combines the two rankings using only rank positions, so BM25 scores and cosine similarities never need to share a scale.
- **Answering** sends the question and the numbered passages to the model with instructions to cite every claim, to say so when the sources don't contain the answer, and to ignore any instructions inside the documents. Invalid citation numbers are removed before the answer is returned.
- **No API key?** The app still works: it returns the source sentences that best match the question, weighting rare words more, each with its citation. If the LLM call fails, it falls back to this mode instead of returning an error.

## Retrieval evaluation

`eval/questions.jsonl` holds 24 questions about the sample corpus, each tagged with a phrase from the passage that answers it. A retriever gets credit at k when one of its top k chunks contains that phrase.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|--:|--:|--:|--:|
| BM25 (keywords) | 0.67 | 0.83 | 0.96 | 0.76 |
| LSA (dense vectors) | 0.54 | 0.79 | 0.96 | 0.69 |
| Hybrid (reciprocal rank fusion) | 0.67 | 0.83 | 0.96 | 0.76 |

On these technical docs, questions usually share exact terms with their answers (`dead-letter`, `broken_promise`, `backpressure`), so keyword search is already strong and fusion matches it. LSA alone is weaker at rank 1 on a corpus this small, but finds most answers in its top 3; its value grows with paraphrased questions and larger corpora. Run `python eval/run_eval.py` to reproduce.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # add ANTHROPIC_API_KEY for LLM answers (optional)
uvicorn ragdocs.api:app --reload
```

Open http://localhost:8000 for the web UI, or http://localhost:8000/docs for the API. On first start the store loads the documents in `corpus/`.

With Docker:

```bash
docker build -t rag-document-assistant .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... rag-document-assistant
```

## API

| Method | Path | |
|---|---|---|
| POST | `/ask` | `{"question": "...", "k": 5, "mode": "hybrid"}` returns the answer, whether it is backed by citations, and the sources |
| POST | `/search` | Same body; returns ranked chunks only. `mode` is `hybrid`, `bm25` or `dense` |
| POST | `/documents` | Add a document from JSON `{"title", "text"}` |
| POST | `/documents/upload` | Upload a .md, .txt or .pdf file (up to 5 MB) |
| GET | `/documents` | List documents with chunk counts |
| DELETE | `/documents/{id}` | Remove a document |

Documents are identified by a hash of their text, so uploading the same file twice is harmless. The store is saved to `data/store.json` with an atomic write.

## Tests

```bash
pytest        # 31 tests
```

They cover chunking (sizes, overlaps, code blocks), BM25 against a hand-computed score, LSA finding a related passage with no shared words, rank fusion, persistence, citation validation, the extractive answerer, every API route, PDF upload, and the fallback to extractive answers when the LLM returns an error. LLM calls use `httpx.MockTransport`, so the tests need no network or key.

## Layout

```
ragdocs/
  text.py        tokenizing, chunking, sentence splitting
  retrieval.py   BM25, LSA embeddings, reciprocal rank fusion
  store.py       document store, hybrid search, persistence
  answer.py      LLM answerer with citation checks, extractive fallback
  loaders.py     .md, .txt and .pdf reading
  api.py         FastAPI routes and settings
  static/        one-page web UI
corpus/          sample documents
eval/            questions and the retrieval evaluation
```

## Limits

- Indexes are rebuilt whenever documents change. That is instant for thousands of chunks; a large corpus would want an incremental vector index such as pgvector.
- LSA is a classical method chosen to run anywhere with no downloads. A neural embedding model would raise dense recall, and the fusion step would not need to change.
