"""Split documents into overlapping chunks that respect paragraph and heading boundaries."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    ord: int
    content: str
    heading: str | None


_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


def _blocks(text: str) -> list[tuple[str | None, str]]:
    """Return (current heading, paragraph) pairs for a Markdown or plain-text document."""
    heading: str | None = None
    out: list[tuple[str | None, str]] = []
    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        para = para.strip()
        if not para:
            continue
        lines = para.splitlines()
        m = _HEADING.match(lines[0])
        if m:
            heading = m.group(1).strip()
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        out.append((heading, para))
    return out


def chunk_text(text: str, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    """Pack paragraphs into chunks of at most `max_words` words.

    Consecutive chunks in the same section share `overlap` words, so a fact that straddles a
    boundary is still retrievable. Sections never share a chunk, because that mixes topics and
    hurts retrieval precision.
    """
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be >= 0 and smaller than max_words")
    chunks: list[Chunk] = []
    buf: list[str] = []
    fresh = 0  # words in buf not yet emitted in a chunk
    section: str | None = None

    def flush() -> None:
        nonlocal buf, fresh
        if fresh:
            chunks.append(Chunk(ord=len(chunks), content=" ".join(buf), heading=section))
            buf = buf[-overlap:] if overlap else []
            fresh = 0

    for heading, para in _blocks(text):
        if heading != section:
            flush()
            buf, section = [], heading
        words = para.split()
        while words:
            room = max_words - len(buf)
            buf.extend(words[:room])
            fresh += min(room, len(words))
            words = words[room:]
            if len(buf) >= max_words:
                flush()
    flush()
    return chunks
