import math

import numpy as np
import pytest

from ragdocs.answer import ExtractiveAnswerer, build_prompt, validate_citations
from ragdocs.retrieval import BM25, LSAEmbedder, rank, reciprocal_rank_fusion
from ragdocs.store import DocumentStore
from ragdocs.text import chunk_markdown, sentences, tokenize

# ---------- text ----------


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("The retries are failing for jobs") == ["retry", "fail", "job"]
    assert "c++" in tokenize("Written in C++ and C#") and "c#" in tokenize("C#")


def test_chunks_follow_headings_and_respect_size():
    doc = "# Intro\n\nShort intro.\n\n## Retries\n\n" + " ".join(f"w{i}" for i in range(400))
    chunks = chunk_markdown("d", doc, max_words=100, overlap=20)
    assert chunks[0].heading == "Intro"
    assert all(len(c.text.split()) <= 100 for c in chunks)
    retry_chunks = [c for c in chunks if c.heading == "Retries"]
    assert len(retry_chunks) >= 4
    # consecutive windows share the overlap words
    first, second = retry_chunks[0].text.split(), retry_chunks[1].text.split()
    assert first[-20:] == second[:20]
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_code_blocks_are_never_split_on_blank_lines_or_headings():
    doc = "# Setup\n\n```bash\n# not a heading\n\npip install x\n```\n\nAfter."
    chunks = chunk_markdown("d", doc)
    assert len(chunks) == 1
    assert "# not a heading" in chunks[0].text and chunks[0].heading == "Setup"


def test_chunk_settings_validated():
    with pytest.raises(ValueError):
        chunk_markdown("d", "x", max_words=10, overlap=10)


def test_sentence_split_keeps_prose_only():
    text = (
        "The first sentence is here. The second one is there!\n\n"
        "```bash\npip install x\n```\n\n| a | b |\n\nThe last sentence comes now."
    )
    assert sentences(text) == [
        "The first sentence is here.",
        "The second one is there!",
        "The last sentence comes now.",
    ]


def test_title_of():
    from ragdocs.text import title_of

    assert title_of("intro\n# Real Title\n## Sub", "file") == "Real Title"
    assert title_of("no heading", "file") == "file"


# ---------- retrieval ----------


def test_bm25_matches_hand_computed_score():
    docs = ["retry job", "queue job job", "worker"]
    bm = BM25(docs, k1=1.5, b=0.75)
    # term "retry": df=1, n=3 -> idf = ln(1 + 2.5/1.5); doc 0 has length 2, avg length 2
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 2))
    assert np.isclose(bm.scores("retry")[0], expected)
    assert bm.scores("retry")[1] == 0


def test_bm25_prefers_rarer_terms_and_shorter_docs():
    docs = ["job queue", "job queue " + "filler " * 30, "job"]
    s = BM25(docs).scores("queue")
    assert s[0] > s[1] > 0 and s[2] == 0


def test_lsa_finds_related_chunk_without_exact_overlap():
    docs = [
        "workers pull jobs from the redis queue and retry failures",
        "redis queue holds jobs for workers",
        "the decision tree splits on gini impurity",
        "gini impurity measures how mixed the classes are in a tree node",
    ]
    lsa = LSAEmbedder(docs, dim=2)
    s = lsa.scores("retry failures")
    assert np.argmax(s) == 0
    assert s[1] > s[2]  # shares the queue/worker topic with doc 0, unlike the tree docs


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])
    assert [i for i, _ in fused][:2] in ([1, 2], [2, 1])
    assert dict(fused)[4] < dict(fused)[3] or dict(fused)[4] == dict(fused)[3]
    assert rank(np.array([0.0, 2.0, 1.0])) == [1, 2]


# ---------- store ----------


@pytest.fixture()
def store():
    s = DocumentStore()
    s.add(
        "Jobs",
        "# Retries\n\nFailed jobs retry with exponential backoff.\n\n"
        "# Dead letter\n\nAfter three attempts a job is dead.",
    )
    s.add("Trees", "# Splits\n\nThe decision tree picks the split with the largest gini decrease.")
    return s


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "dense"])
def test_search_modes_find_the_right_chunk(store, mode):
    hits = store.search("how are failed jobs retried", k=2, mode=mode)
    assert hits[0].title == "Jobs" and "backoff" in hits[0].chunk.text


def test_adding_same_text_twice_is_idempotent(store):
    before = len(store.list())
    store.add("Trees again", "# Splits\n\nThe decision tree picks the split with the largest gini decrease.")
    assert len(store.list()) == before


def test_delete_and_persistence(tmp_path):
    path = tmp_path / "store.json"
    s = DocumentStore(path)
    doc = s.add("A", "alpha beta gamma")
    s.add("B", "delta epsilon")
    reopened = DocumentStore(path)
    assert {d.title for d in reopened.list()} == {"A", "B"}
    assert reopened.delete(doc.id) and not reopened.delete(doc.id)
    assert [d.title for d in DocumentStore(path).list()] == ["B"]


def test_empty_inputs():
    s = DocumentStore()
    assert s.search("anything") == []
    with pytest.raises(ValueError):
        s.add("blank", "   ")
    s.add("one", "only one chunk here")
    assert s.search("one")[0].title == "one"
    assert s.search("   ") == []


# ---------- answers ----------


def test_prompt_numbers_sources(store):
    hits = store.search("retry", k=2)
    prompt = build_prompt("How do retries work?", hits)
    assert prompt.startswith("Sources:") and "[1] Jobs > Retries" in prompt and prompt.endswith("How do retries work?")


def test_invalid_citations_are_removed():
    ans = validate_citations("Jobs back off exponentially [1]. They die after three tries [7].", n_sources=2)
    assert ans.text == "Jobs back off exponentially [1]. They die after three tries."
    assert ans.citations == [1] and ans.supported


def test_uncited_answer_is_flagged_but_refusal_is_fine():
    assert not validate_citations("Jobs are retried forever.", 3).supported
    assert validate_citations("The sources don't contain that information.", 3).supported


def test_extractive_answer_cites_its_sentences(store):
    hits = store.search("what happens after three attempts", k=3)
    ans = ExtractiveAnswerer(max_sentences=1).answer("what happens after three attempts", hits)
    assert "dead" in ans.text and ans.text.endswith("]")
    n = ans.citations[0]
    assert "dead" in hits[n - 1].chunk.text


def test_extractive_with_nothing_found():
    assert ExtractiveAnswerer().answer("anything", []).citations == []
