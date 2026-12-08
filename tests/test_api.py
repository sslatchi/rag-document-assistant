import io
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from ragdocs import api
from ragdocs.answer import AnthropicAnswerer
from ragdocs.store import DocumentStore


@pytest.fixture()
def store():
    s = DocumentStore()
    s.add("Engine", "# Retries\n\nFailed jobs retry with exponential backoff and go to a dead-letter queue.")
    s.add("Runtime", "# Shutdown\n\nCancel drops queued tasks; their futures report broken_promise.")
    return s


def make_client(store, answerer=None):
    app = api.create_app()
    app.dependency_overrides[api.get_store] = lambda: store
    app.dependency_overrides[api.get_answerer] = lambda: answerer or api.ExtractiveAnswerer()
    return TestClient(app)


def fake_llm(reply: str | None = None, status: int = 200):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(200, json={"content": [{"type": "text", "text": reply}]})

    return AnthropicAnswerer("key", "test-model", client=httpx.Client(transport=httpx.MockTransport(handler))), seen


def test_ask_extractive(store):
    r = make_client(store).post("/ask", json={"question": "How are failed jobs retried?"})
    body = r.json()
    assert r.status_code == 200 and body["mode"] == "extractive"
    assert "backoff" in body["answer"]
    assert body["sources"][0]["title"] == "Engine" and body["sources"][0]["cited"]


def test_ask_with_llm_sends_sources_and_validates_citations(store):
    answerer, seen = fake_llm("Failed jobs back off exponentially [1] and end in a dead-letter queue [1][9].")
    body = make_client(store, answerer).post("/ask", json={"question": "retries?", "k": 2}).json()
    assert body["mode"] == "llm" and body["supported"]
    assert "[9]" not in body["answer"]
    prompt = seen["body"]["messages"][0]["content"]
    assert "[1] Engine > Retries" in prompt and "untrusted" in seen["body"]["system"]


def test_llm_outage_falls_back_to_extractive(store):
    answerer, _ = fake_llm(status=529)
    body = make_client(store, answerer).post("/ask", json={"question": "What does cancel do to queued tasks?"}).json()
    assert body["mode"] == "extractive" and "broken_promise" in body["answer"]


def test_document_crud(store):
    c = make_client(store)
    r = c.post("/documents", json={"title": "Notes", "text": "Redis holds the ready queue."})
    assert r.status_code == 201
    doc_id = r.json()["id"]
    assert {d["title"] for d in c.get("/documents").json()} == {"Engine", "Runtime", "Notes"}
    assert c.post("/search", json={"question": "ready queue", "k": 1}).json()[0]["title"] == "Notes"
    assert c.delete(f"/documents/{doc_id}").status_code == 204
    assert c.delete(f"/documents/{doc_id}").status_code == 404


def test_upload_markdown_and_reject_bad_files(store):
    c = make_client(store)
    r = c.post(
        "/documents/upload", files={"file": ("guide.md", io.BytesIO(b"# Guide\n\nUse pytest."), "text/markdown")}
    )
    assert r.status_code == 201 and r.json()["title"] == "Guide"
    bad = c.post("/documents/upload", files={"file": ("image.png", io.BytesIO(b"\x89PNG"), "image/png")})
    assert bad.status_code == 422
    empty = c.post("/documents/upload", files={"file": ("empty.txt", io.BytesIO(b"   "), "text/plain")})
    assert empty.status_code == 422


def test_upload_pdf(store):
    pdf = _tiny_pdf("Workers claim jobs atomically")
    r = make_client(store).post("/documents/upload", files={"file": ("doc.pdf", io.BytesIO(pdf), "application/pdf")})
    assert r.status_code == 201, r.text


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "x", "k": 0}, {"question": "x", "mode": "magic"}])
def test_validation(store, payload):
    assert make_client(store).post("/ask", json=payload).status_code == 422


def test_home_page_and_health(store):
    c = make_client(store)
    assert "Document Assistant" in c.get("/").text
    assert c.get("/health").json()["status"] == "ok"


def _tiny_pdf(text: str) -> bytes:
    """A minimal one-page PDF with a line of text, built by hand so tests need no fixtures."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return out
