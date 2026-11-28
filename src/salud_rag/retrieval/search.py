"""Rank chunk vectors against a query with cosine similarity.

The corpus is small (a few thousand chunks of 384 dimensions), so an exhaustive
scan in plain Python is fast enough and keeps this module dependency-free. The
index would move to a vector database if the corpus grew by orders of magnitude.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from salud_rag.retrieval.embeddings import normalize_vector, vector_norm


@dataclass(frozen=True)
class RankedChunk:
    """A chunk and its embedding, as stored in the vector index."""

    chunk_id: str
    topic_id: int
    title: str
    text: str
    vector: list[float]
    url: str = ""
    score: float = field(default=0.0, compare=False)


def _cosine(query: Sequence[float], vector: Sequence[float]) -> float:
    # Both sides are normalized first, so the dot product is the cosine.
    return sum(a * b for a, b in zip(query, vector, strict=True))


def search(
    query_vector: Sequence[float],
    index: Sequence[RankedChunk],
    top_k: int,
) -> list[RankedChunk]:
    """Return the `top_k` most similar chunks, highest cosine similarity first.

    Zero-length vectors carry no direction and are skipped. Ties keep index
    order so repeated searches stay deterministic.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    if not index:
        return []

    dimensions = len(query_vector)
    for chunk in index:
        if len(chunk.vector) != dimensions:
            raise ValueError(
                f"Dimension mismatch for chunk {chunk.chunk_id}: "
                f"query has {dimensions}, chunk has {len(chunk.vector)}"
            )

    normalized_query = normalize_vector(query_vector)
    if vector_norm(normalized_query) == 0.0:
        return []

    scored: list[RankedChunk] = []
    for chunk in index:
        normalized = normalize_vector(chunk.vector)
        if vector_norm(normalized) == 0.0:
            continue
        scored.append(
            RankedChunk(
                chunk_id=chunk.chunk_id,
                topic_id=chunk.topic_id,
                title=chunk.title,
                text=chunk.text,
                vector=chunk.vector,
                url=chunk.url,
                score=_cosine(normalized_query, normalized),
            )
        )

    scored.sort(key=lambda chunk: -chunk.score)  # stable: ties keep index order
    return scored[:top_k]


def index_from_rows(rows: Sequence[Mapping[str, object]]) -> list[RankedChunk]:
    """Build a searchable index from embedding-table rows.

    Each row needs `chunk_id`, `topic_id`, `title`, `text`, and `embedding`.
    `url` is optional and used for citations.
    """
    index: list[RankedChunk] = []
    for row in rows:
        embedding = row.get("embedding")
        if not embedding:
            raise ValueError(f"Row {row.get('chunk_id')} has no embedding")
        index.append(
            RankedChunk(
                chunk_id=str(row["chunk_id"]),
                topic_id=int(row["topic_id"]),  # type: ignore[arg-type]
                title=str(row["title"]),
                text=str(row["text"]),
                url=str(row.get("url") or ""),
                vector=[float(value) for value in embedding],  # type: ignore[union-attr]
            )
        )
    return index
