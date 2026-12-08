"""Tokenizing and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its of on or
    so than that the their them then there these they this to was we what when where which who why
    will with you your""".split()
)
_WORD = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*[+#]*")  # keeps c++, c#, node.js, 3.37 whole


def _stem(word: str) -> str:
    """A light suffix stripper: enough to match 'retries' with 'retry' and 'tests' with 'test'."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    heading: str  # nearest Markdown heading above the chunk, for context in citations
    text: str


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def chunk_markdown(doc_id: str, text: str, max_words: int = 160, overlap: int = 30) -> list[Chunk]:
    """Splits a document into chunks of about max_words words.

    Splits on paragraph boundaries first and never inside a fenced code block, then
    packs paragraphs into chunks. A paragraph longer than max_words is cut into word
    windows that overlap by `overlap` words, so a sentence on a boundary is never lost.
    """
    if max_words <= overlap:
        raise ValueError("max_words must be larger than overlap")

    sections: list[tuple[str, str]] = []  # (heading, paragraph)
    heading, buf, in_code = "", [], False
    for line in text.splitlines():
        if _FENCE.match(line.strip()):
            in_code = not in_code
            buf.append(line)
            continue
        m = None if in_code else _HEADING.match(line)
        if m:
            if buf:
                sections.append((heading, "\n".join(buf).strip()))
                buf = []
            heading = m.group(2).strip()
        elif not in_code and not line.strip():
            if buf:
                sections.append((heading, "\n".join(buf).strip()))
                buf = []
        else:
            buf.append(line)
    if buf:
        sections.append((heading, "\n".join(buf).strip()))

    chunks: list[Chunk] = []
    current: list[str] = []
    current_heading = ""

    def flush() -> None:
        if current:
            chunks.append(Chunk(doc_id, len(chunks), current_heading, "\n\n".join(current)))
            current.clear()

    for head, para in sections:
        if not para:
            continue
        words = para.split()
        if head != current_heading or sum(len(p.split()) for p in current) + len(words) > max_words:
            flush()
            current_heading = head
        if len(words) <= max_words:
            current.append(para)
            continue
        flush()
        chunks.extend(_split_long(doc_id, len(chunks), head, para, max_words, overlap))
    flush()
    return chunks


def _split_long(doc_id: str, start: int, heading: str, para: str, max_words: int, overlap: int) -> list[Chunk]:
    """Packs the lines of a long paragraph (often a list) into windows, keeping line breaks.
    The last lines of each window, up to `overlap` words, are repeated at the start of the next."""
    units: list[str] = []
    for line in para.splitlines():
        words = line.split()
        if len(words) <= max_words:
            units.append(line)
            continue
        step = max_words - overlap
        units.extend(" ".join(words[i : i + max_words]) for i in range(0, len(words) - overlap, step))
    out: list[Chunk] = []
    window: list[str] = []
    size = 0
    for unit in units:
        n = len(unit.split())
        if window and size + n > max_words:
            out.append(Chunk(doc_id, start + len(out), heading, "\n".join(window)))
            carry: list[str] = []
            carried = 0
            for prev in reversed(window):
                if carried + len(prev.split()) > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev.split())
            window, size = carry, carried
        window.append(unit)
        size += n
    if window:
        out.append(Chunk(doc_id, start + len(out), heading, "\n".join(window)))
    return out


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`*\[(])")
_CODE_BLOCK = re.compile(r"```.*?(```|$)", re.S)


def sentences(text: str) -> list[str]:
    """Prose sentences only: code blocks, tables and diagram lines are skipped."""
    out = []
    text = _CODE_BLOCK.sub("\n\n", text)
    for block in re.split(r"\n\s*\n", text):
        # list items and table rows are separate units; plain wrapped lines join up
        units, current = [], []
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("|"):
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                if len(cells) >= 2 and not set("".join(cells)) <= set("-: "):
                    # a table row reads as "first cell: the rest"
                    if current:
                        units.append(" ".join(current))
                        current = []
                    units.append(f"{cells[0]}: {' '.join(c for c in cells[1:] if c)}")
                continue
            if stripped.startswith(("#", ">", "![")) or not stripped:
                continue
            if re.match(r"^([-*+]|\d+\.)\s", stripped) and current:
                units.append(" ".join(current))
                current = []
            current.append(stripped)
        if current:
            units.append(" ".join(current))
        for unit in units:
            unit = re.sub(r"^([-*+]|\d+\.)\s+", "", unit).replace("**", "")
            for sent in _SENTENCE.split(unit):
                sent = sent.strip()
                letters = sum(ch.isalpha() or ch == " " for ch in sent)
                if len(sent) >= 20 and letters / len(sent) > 0.75:
                    out.append(sent)
    return out


def title_of(markdown: str, fallback: str) -> str:
    """The first top-level heading, or the fallback."""
    m = re.search(r"^#\s+(.+)$", markdown, re.M)
    return m.group(1).strip() if m else fallback
