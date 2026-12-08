"""Reads uploaded files into plain text."""

from __future__ import annotations

import io
from pathlib import PurePath

MAX_BYTES = 5 * 1024 * 1024
TEXT_TYPES = {".md", ".markdown", ".txt", ".rst"}


class UnsupportedFile(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_BYTES:
        raise UnsupportedFile("File is larger than 5 MB")
    suffix = PurePath(filename).suffix.lower()
    if suffix in TEXT_TYPES:
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnsupportedFile("Text files must be UTF-8") from exc
    if suffix == ".pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [page.extract_text() or "" for page in reader.pages]
        except Exception as exc:  # pypdf raises many types for malformed files
            raise UnsupportedFile("Could not read that PDF") from exc
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        if not text:
            raise UnsupportedFile("That PDF has no extractable text (it may be a scanned image)")
        return text
    raise UnsupportedFile(f"Unsupported file type '{suffix or filename}'. Use .md, .txt or .pdf")
