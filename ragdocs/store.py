"""Document store: holds documents and their chunks, and searches them."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .retrieval import BM25, LSAEmbedder, rank, reciprocal_rank_fusion
from .text import Chunk, chunk_markdown

Mode = Literal["hybrid", "bm25", "dense"]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    n_chunks: int
    n_words: int


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    title: str
    score: float


class DocumentStore:
    """Thread-safe in-memory store, optionally saved to a JSON file.

    Indexes are rebuilt when documents change. That keeps the code simple and is fast
    for thousands of chunks; a larger corpus would want an incremental vector index.
    """

    def __init__(self, path: str | Path | None = None, max_words: int = 160, overlap: int = 30):
        self.path = Path(path) if path else None
        self.max_words, self.overlap = max_words, overlap
        self._lock = threading.RLock()
        self._docs: dict[str, tuple[str, str]] = {}  # id -> (title, text)
        self._chunks: list[Chunk] = []
        self._bm25: BM25 | None = None
        self._lsa: LSAEmbedder | None = None
        if self.path and self.path.exists():
            data = json.loads(self.path.read_text())
            self._docs = {d["id"]: (d["title"], d["text"]) for d in data["documents"]}
            self._rebuild()

    # ---------- documents ----------

    def add(self, title: str, text: str) -> Document:
        text = text.strip()
        if not text:
            raise ValueError("Document is empty")
        doc_id = hashlib.sha256(text.encode()).hexdigest()[:12]  # same text, same id: re-adding is a no-op
        with self._lock:
            self._docs[doc_id] = (title, text)
            self._rebuild()
            self._save()
            return self._describe(doc_id)

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if self._docs.pop(doc_id, None) is None:
                return False
            self._rebuild()
            self._save()
            return True

    def list(self) -> list[Document]:
        with self._lock:
            return [self._describe(d) for d in self._docs]

    def get(self, doc_id: str) -> Document | None:
        with self._lock:
            return self._describe(doc_id) if doc_id in self._docs else None

    def _describe(self, doc_id: str) -> Document:
        title, text = self._docs[doc_id]
        n_chunks = sum(1 for c in self._chunks if c.doc_id == doc_id)
        return Document(doc_id, title, n_chunks, len(text.split()))

    # ---------- search ----------

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid") -> list[Hit]:
        with self._lock:
            if not self._chunks or not query.strip():
                return []
            bm25_scores = self._bm25.scores(query)
            dense_scores = self._lsa.scores(query)
            if mode == "bm25":
                ranked = [(i, float(bm25_scores[i])) for i in rank(bm25_scores)]
            elif mode == "dense":
                ranked = [(i, float(dense_scores[i])) for i in rank(dense_scores)]
            else:
                ranked = reciprocal_rank_fusion([rank(bm25_scores), rank(dense_scores)])
            return [
                Hit(self._chunks[i], self._docs[self._chunks[i].doc_id][0], round(score, 5)) for i, score in ranked[:k]
            ]

    # ---------- internals ----------

    def _rebuild(self) -> None:
        self._chunks = []
        for doc_id, (_title, text) in self._docs.items():
            self._chunks.extend(chunk_markdown(doc_id, text, self.max_words, self.overlap))
        texts = [f"{c.heading}\n{c.text}" for c in self._chunks]  # headings carry useful words
        self._bm25 = BM25(texts) if texts else None
        self._lsa = LSAEmbedder(texts) if len(texts) > 1 else None
        if self._lsa is None and texts:
            self._lsa = _SingleChunk()

    def _save(self) -> None:
        if not self.path:
            return
        data = {"documents": [{"id": i, "title": t, "text": x} for i, (t, x) in self._docs.items()]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(self.path)  # atomic on POSIX: a crash never leaves a half-written file


class _SingleChunk:
    """With one chunk there is nothing to reduce; every query matches it equally."""

    def scores(self, query: str) -> np.ndarray:
        return np.ones(1)


def hit_to_dict(hit: Hit) -> dict:
    return {"title": hit.title, "score": hit.score, **asdict(hit.chunk)}
