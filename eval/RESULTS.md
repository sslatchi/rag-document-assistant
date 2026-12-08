# Retrieval evaluation

24 questions over 5 documents (47 chunks).

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|--:|--:|--:|--:|
| BM25 (keywords) | 0.67 | 0.83 | 0.96 | 0.76 |
| LSA (dense vectors) | 0.54 | 0.79 | 0.96 | 0.69 |
| Hybrid (reciprocal rank fusion) | 0.67 | 0.83 | 0.96 | 0.76 |
