"""Embedding helpers for the multilingual-e5 model.

`intfloat/multilingual-e5-small` expects every input to carry a task prefix:
`passage: ` for indexed text and `query: ` for search input. Using the same
prefix for both silently degrades retrieval quality, so the prefixes live here
as one place to get them right.
"""

import math
from collections.abc import Sequence

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIMENSIONS = 384

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


def _prefixed(text: str, prefix: str) -> str:
    collapsed = " ".join(text.split())
    if not collapsed:
        raise ValueError("Cannot embed empty text")
    if collapsed.startswith(prefix):
        return collapsed
    return f"{prefix}{collapsed}"


def format_passage(text: str) -> str:
    """Format indexed text with the passage prefix."""
    return _prefixed(text, PASSAGE_PREFIX)


def format_query(text: str) -> str:
    """Format search input with the query prefix."""
    return _prefixed(text, QUERY_PREFIX)


def vector_norm(vector: Sequence[float]) -> float:
    """Euclidean length of `vector`."""
    return math.sqrt(sum(value * value for value in vector))


def normalize_vector(vector: Sequence[float]) -> list[float]:
    """Scale `vector` to unit length, leaving a zero vector unchanged."""
    norm = vector_norm(vector)
    if norm == 0.0:
        return [float(value) for value in vector]
    return [value / norm for value in vector]
