"""HTTP API and a one-page web UI."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .answer import Answerer, AnthropicAnswerer, ExtractiveAnswerer
from .loaders import UnsupportedFile, extract_text
from .store import DocumentStore, hit_to_dict
from .text import title_of

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str | None = None
    llm_model: str = "claude-sonnet-5-5"
    store_path: str = "data/store.json"
    seed_dir: str | None = "corpus"  # documents loaded on first start when the store is empty


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_store() -> DocumentStore:
    s = get_settings()
    Path(s.store_path).parent.mkdir(parents=True, exist_ok=True)
    store = DocumentStore(s.store_path)
    if not store.list() and s.seed_dir and Path(s.seed_dir).is_dir():
        for f in sorted(Path(s.seed_dir).glob("*.md")):
            text = f.read_text()
            store.add(title_of(text, f.stem), text)
    return store


@lru_cache
def get_answerer() -> Answerer:
    s = get_settings()
    if s.anthropic_api_key:
        return AnthropicAnswerer(s.anthropic_api_key, s.llm_model)
    return ExtractiveAnswerer()


Store = Annotated[DocumentStore, Depends(get_store)]


class TextDocument(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2_000_000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(5, ge=1, le=20)
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Document Assistant",
        version="1.0.0",
        description="Ask questions about your documents and get answers with citations.",
    )

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.post("/documents", status_code=201)
    def add_text(doc: TextDocument, store: Store) -> dict:
        try:
            return store.add(doc.title, doc.text).__dict__
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/documents/upload", status_code=201)
    async def upload(file: Annotated[UploadFile, File()], store: Store) -> dict:
        data = await file.read()
        try:
            text = extract_text(file.filename or "upload", data)
            return store.add(title_of(text, Path(file.filename or "upload").stem), text).__dict__
        except (UnsupportedFile, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/documents")
    def list_documents(store: Store) -> list[dict]:
        return [d.__dict__ for d in store.list()]

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str, store: Store) -> None:
        if not store.delete(doc_id):
            raise HTTPException(404, f"Document {doc_id} not found")

    @app.post("/search")
    def search(q: Question, store: Store) -> list[dict]:
        return [hit_to_dict(h) for h in store.search(q.question, q.k, q.mode)]

    @app.post("/ask")
    def ask(q: Question, store: Store, answerer: Annotated[Answerer, Depends(get_answerer)]) -> dict:
        hits = store.search(q.question, q.k, q.mode)
        try:
            ans = answerer.answer(q.question, hits)
        except httpx.HTTPError as exc:
            # Fall back to extractive answers rather than failing the request.
            log.warning("LLM call failed, using extractive answer: %s", exc)
            ans = ExtractiveAnswerer().answer(q.question, hits)
        return {
            "answer": ans.text,
            "mode": ans.mode,
            "supported": ans.supported,
            "sources": [{"n": n, **hit_to_dict(h), "cited": n in ans.citations} for n, h in enumerate(hits, 1)],
        }

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "llm": get_settings().anthropic_api_key is not None}

    return app


app = create_app()
