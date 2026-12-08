"""Retrievers: BM25 (keyword), LSA (dense vectors), and reciprocal rank fusion of the two."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from .text import tokenize


class BM25:
    """Okapi BM25. Scores a chunk by how often it uses the query's rarer words, with
    diminishing returns for repeats (k1) and a penalty for long chunks (b)."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(self.docs) else 0.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        # BM25+ style idf that is never negative, even for words in most chunks
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        terms = tokenize(query)
        if not terms or not self.docs:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avg_len or 1))
        for term in set(terms):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self.docs], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


class LSAEmbedder:
    """Latent semantic analysis: TF-IDF vectors reduced with a truncated SVD.

    Chunks that use related words end up close together even without exact word overlap,
    so this catches matches BM25 misses. Needs no API key or model download.
    """

    def __init__(self, texts: Sequence[str], dim: int = 96):
        tokenized = [tokenize(t) for t in texts]
        vocab = sorted({w for toks in tokenized for w in toks})
        self.vocab = {w: i for i, w in enumerate(vocab)}
        n = len(texts)
        df = np.zeros(len(vocab))
        tf = np.zeros((n, len(vocab)))
        for row, toks in enumerate(tokenized):
            for w, c in Counter(toks).items():
                tf[row, self.vocab[w]] = 1 + math.log(c)  # sublinear term frequency
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + n) / (1 + df)) + 1
        M = tf * self.idf
        M /= np.linalg.norm(M, axis=1, keepdims=True).clip(min=1e-12)
        k = max(1, min(dim, n - 1, len(vocab)))
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        self.components = Vt[:k]
        self.doc_vectors = self._normalize(M @ self.components.T)

    @staticmethod
    def _normalize(V: np.ndarray) -> np.ndarray:
        return V / np.linalg.norm(V, axis=-1, keepdims=True).clip(min=1e-12)

    def embed_query(self, query: str) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for w, c in Counter(tokenize(query)).items():
            if w in self.vocab:
                v[self.vocab[w]] = (1 + math.log(c)) * self.idf[self.vocab[w]]
        if not v.any():
            return np.zeros(self.components.shape[0])
        return self._normalize(v @ self.components.T)

    def scores(self, query: str) -> np.ndarray:
        return self.doc_vectors @ self.embed_query(query)  # cosine similarity


def rank(scores: np.ndarray) -> list[int]:
    """Indices with a positive score, best first."""
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order if scores[i] > 0]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Merge ranked lists. Each item scores sum(1 / (k + rank)).

    Only ranks are used, so BM25 scores and cosine similarities don't have to be on
    the same scale. Ties go to whichever item the first list ranked higher.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for r, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + r)
    first = {item: r for r, item in enumerate(rankings[0])} if rankings else {}
    return sorted(fused.items(), key=lambda kv: (-round(kv[1], 12), first.get(kv[0], len(first)), kv[0]))
