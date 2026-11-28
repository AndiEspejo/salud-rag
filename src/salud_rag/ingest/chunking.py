"""Chunk MedlinePlus topic summaries into fixed-size, overlapping windows.

Version `v1-fixed-words` splits a topic summary on whitespace and emits word
windows of `CHUNK_WORDS` with `CHUNK_OVERLAP_WORDS` of overlap between
consecutive chunks. Line breaks and repeated spaces from the parser are
normalized away first, so a chunk never starts or ends with stray whitespace.
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

CHUNK_VERSION = "v1-fixed-words"
CHUNK_WORDS = 130
CHUNK_OVERLAP_WORDS = 20


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    topic_id: int
    chunk_index: int
    chunk_version: str
    language: str
    title: str
    url: str
    text: str
    word_count: int


def chunk_text(
    text: str, words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS
) -> list[str]:
    """Split `text` into overlapping word windows; blank text yields no chunks."""
    if words <= 0:
        raise ValueError(f"words must be positive, got {words}")
    if overlap < 0:
        raise ValueError(f"overlap must not be negative, got {overlap}")
    if overlap >= words:
        raise ValueError(f"overlap ({overlap}) must be smaller than words ({words})")

    tokens = text.split()
    if not tokens:
        return []

    step = words - overlap
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        chunks.append(" ".join(tokens[start : start + words]))
        if start + words >= len(tokens):
            break
        start += step
    return chunks


def _chunk_id(topic_id: int, index: int, version: str) -> str:
    payload = f"{version}:{topic_id}:{index}".encode()
    return hashlib.sha256(payload).hexdigest()[:32]


def chunk_topic(
    topic: object,
    words: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    """Chunk one topic record, keeping its metadata on every chunk.

    `topic` accepts the parser's `Topic` dataclass or a Delta row (a mapping) with
    the keys `topic_id`, `language`, `title`, `url`, and `summary_text`.
    """

    def field(name: str) -> object:
        if isinstance(topic, Mapping):
            return topic[name]
        return getattr(topic, name)

    topic_id = int(field("topic_id"))  # type: ignore[arg-type]
    language = str(field("language"))
    title = str(field("title"))
    url = str(field("url"))
    summary_text = str(field("summary_text"))

    return [
        Chunk(
            chunk_id=_chunk_id(topic_id, index, CHUNK_VERSION),
            topic_id=topic_id,
            chunk_index=index,
            chunk_version=CHUNK_VERSION,
            language=language,
            title=title,
            url=url,
            text=text,
            word_count=len(text.split()),
        )
        for index, text in enumerate(chunk_text(summary_text, words=words, overlap=overlap))
    ]
