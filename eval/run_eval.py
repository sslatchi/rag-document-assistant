"""Measures how often each retriever finds the passage that answers the question.

Each question in questions.jsonl names a phrase from the answering passage. A retriever
gets credit at k when one of its top k chunks contains that phrase. This is stricter than
finding the right document: it checks the retriever found the right part of it.

    python eval/run_eval.py           # print the table
    python eval/run_eval.py --write   # also save eval/RESULTS.md
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragdocs.store import DocumentStore  # noqa: E402


def evaluate(store: DocumentStore, questions: list[dict], ids: dict[str, str], mode: str) -> dict:
    hits_at = {1: 0, 3: 0, 5: 0}
    rr = 0.0
    for item in questions:
        target = ids[item["doc"]]
        results = store.search(item["q"], k=10, mode=mode)
        pos = next(
            (r for r, h in enumerate(results, 1) if h.chunk.doc_id == target and item["has"] in h.chunk.text),
            None,
        )
        if pos:
            rr += 1 / pos
            for k in hits_at:
                hits_at[k] += pos <= k
    n = len(questions)
    return {"recall@1": hits_at[1] / n, "recall@3": hits_at[3] / n, "recall@5": hits_at[5] / n, "mrr": rr / n}


def main() -> str:
    store = DocumentStore()
    ids = {f.stem: store.add(f.stem, f.read_text()).id for f in sorted((ROOT / "corpus").glob("*.md"))}
    questions = [json.loads(line) for line in (ROOT / "eval/questions.jsonl").read_text().splitlines() if line]
    rows = ["| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |", "|---|--:|--:|--:|--:|"]
    names = {"bm25": "BM25 (keywords)", "dense": "LSA (dense vectors)", "hybrid": "Hybrid (reciprocal rank fusion)"}
    for mode, name in names.items():
        m = evaluate(store, questions, ids, mode)
        rows.append(f"| {name} | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} | {m['mrr']:.2f} |")
    chunks = sum(d.n_chunks for d in store.list())
    return f"{len(questions)} questions over {len(ids)} documents ({chunks} chunks).\n\n" + "\n".join(rows)


if __name__ == "__main__":
    report = main()
    print(report)
    if "--write" in sys.argv:
        (ROOT / "eval/RESULTS.md").write_text("# Retrieval evaluation\n\n" + report + "\n")
