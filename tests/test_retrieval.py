import math

import pytest

from salud_rag.retrieval.embeddings import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
    format_passage,
    format_query,
    normalize_vector,
    vector_norm,
)
from salud_rag.retrieval.search import RankedChunk, search


def test_model_constants_match_the_project_decision():
    assert EMBEDDING_MODEL == "intfloat/multilingual-e5-small"
    assert EMBEDDING_DIMENSIONS == 384


def test_passages_and_queries_get_their_own_required_prefix():
    assert format_passage("Dolor de cabeza") == "passage: Dolor de cabeza"
    assert format_query("¿Qué es la migraña?") == "query: ¿Qué es la migraña?"
    assert PASSAGE_PREFIX == "passage: "
    assert QUERY_PREFIX == "query: "


def test_prefix_is_applied_once_even_if_the_text_already_has_it():
    assert format_passage("passage: ya prefijado") == "passage: ya prefijado"
    assert format_query("query: ya prefijado") == "query: ya prefijado"


def test_prefix_formatting_collapses_whitespace_and_strips():
    assert format_passage("  Dolor \n de   cabeza  ") == "passage: Dolor de cabeza"


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_prefix_formatting_rejects_empty_text(text):
    with pytest.raises(ValueError):
        format_passage(text)
    with pytest.raises(ValueError):
        format_query(text)


def test_vector_norm_is_the_euclidean_length():
    assert vector_norm([3.0, 4.0]) == 5.0
    assert vector_norm([0.0, 0.0]) == 0.0
    assert vector_norm([1.0, 1.0, 1.0]) == pytest.approx(math.sqrt(3))


def test_normalize_vector_scales_to_unit_length():
    normalized = normalize_vector([3.0, 4.0])

    assert normalized == pytest.approx([0.6, 0.8])
    assert vector_norm(normalized) == pytest.approx(1.0)


def test_normalize_vector_keeps_a_zero_vector_unchanged():
    # A zero vector has no direction; scaling it would divide by zero.
    assert normalize_vector([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]


def test_search_ranks_the_closest_vector_first():
    index = [
        RankedChunk(chunk_id="a", topic_id=1, title="A", text="uno", vector=[1.0, 0.0]),
        RankedChunk(chunk_id="b", topic_id=2, title="B", text="dos", vector=[0.9, 0.1]),
        RankedChunk(chunk_id="c", topic_id=3, title="C", text="tres", vector=[0.0, 1.0]),
    ]

    results = search([1.0, 0.0], index, top_k=2)

    assert [chunk.chunk_id for chunk in results] == ["a", "b"]


def test_search_returns_cosine_similarity_scores():
    index = [RankedChunk(chunk_id="a", topic_id=1, title="A", text="uno", vector=[1.0, 0.0])]

    results = search([1.0, 0.0], index, top_k=1)

    assert results[0].score == pytest.approx(1.0)


def test_search_is_scale_invariant_because_it_normalizes():
    unnormalized = [
        RankedChunk(chunk_id="a", topic_id=1, title="A", text="uno", vector=[100.0, 0.0]),
        RankedChunk(chunk_id="b", topic_id=2, title="B", text="dos", vector=[0.0, 5.0]),
    ]

    results = search([2.0, 0.0], unnormalized, top_k=2)

    assert [chunk.chunk_id for chunk in results] == ["a", "b"]
    assert results[0].score == pytest.approx(1.0)


def test_search_honours_top_k_and_ordering_on_ties():
    index = [
        RankedChunk(chunk_id=cid, topic_id=i, title=cid, text=cid, vector=[1.0, 0.0])
        for i, cid in enumerate(["z", "y", "x"])
    ]

    results = search([1.0, 0.0], index, top_k=2)

    # Equal scores keep the index order, so results stay deterministic.
    assert [chunk.chunk_id for chunk in results] == ["z", "y"]


def test_search_clamps_top_k_to_the_number_of_indexed_chunks():
    index = [RankedChunk(chunk_id="a", topic_id=1, title="A", text="uno", vector=[1.0, 0.0])]

    assert len(search([1.0, 0.0], index, top_k=10)) == 1


@pytest.mark.parametrize("top_k", [0, -1])
def test_search_rejects_a_non_positive_top_k(top_k):
    index = [RankedChunk(chunk_id="a", topic_id=1, title="A", text="uno", vector=[1.0, 0.0])]

    with pytest.raises(ValueError):
        search([1.0, 0.0], index, top_k=top_k)


def test_search_with_an_empty_index_returns_nothing():
    assert search([1.0, 0.0], [], top_k=5) == []


def test_search_rejects_a_dimension_mismatch():
    index = [RankedChunk(chunk_id="a", topic_id=1, title="A", text="uno", vector=[1.0, 0.0, 0.0])]

    with pytest.raises(ValueError):
        search([1.0, 0.0], index, top_k=1)


def test_search_skips_zero_vectors_that_have_no_direction():
    index = [
        RankedChunk(chunk_id="zero", topic_id=1, title="Z", text="z", vector=[0.0, 0.0]),
        RankedChunk(chunk_id="real", topic_id=2, title="R", text="r", vector=[1.0, 0.0]),
    ]

    results = search([1.0, 0.0], index, top_k=2)

    assert [chunk.chunk_id for chunk in results] == ["real"]


def test_search_matches_the_analytic_cosine_of_known_angles():
    import math

    def unit(degrees):
        radians = math.radians(degrees)
        return [math.cos(radians), math.sin(radians)]

    angles = {"0deg": 0, "30deg": 30, "90deg": 90, "180deg": 180}
    index = [
        RankedChunk(chunk_id=name, topic_id=i, title=name, text=name, vector=unit(angle))
        for i, (name, angle) in enumerate(angles.items())
    ]

    results = search(unit(20), index, top_k=len(index))

    for chunk in results:
        expected = math.cos(math.radians(angles[chunk.chunk_id] - 20))
        assert chunk.score == pytest.approx(expected, abs=1e-12)

    assert [chunk.chunk_id for chunk in results] == ["30deg", "0deg", "90deg", "180deg"]


def test_search_rejects_a_zero_query_vector():
    index = [RankedChunk(chunk_id="a", topic_id=1, title="A", text="a", vector=[1.0, 0.0])]

    assert search([0.0, 0.0], index, top_k=1) == []


def test_load_index_builds_ranked_chunks_from_table_rows():
    from salud_rag.retrieval.search import index_from_rows

    rows = [
        {
            "chunk_id": "c1",
            "topic_id": 7,
            "title": "Migraña",
            "text": "Dolor de cabeza",
            "url": "https://example.test/m",
            "embedding": [1.0, 0.0],
        },
        {
            "chunk_id": "c2",
            "topic_id": 8,
            "title": "Asma",
            "text": "Dificultad para respirar",
            "url": "https://example.test/a",
            "embedding": [0.0, 1.0],
        },
    ]

    index = index_from_rows(rows)

    assert [chunk.chunk_id for chunk in index] == ["c1", "c2"]
    assert index[0].title == "Migraña"
    assert index[0].url == "https://example.test/m"
    assert index[0].vector == [1.0, 0.0]


def test_index_from_rows_rejects_rows_without_an_embedding():
    from salud_rag.retrieval.search import index_from_rows

    with pytest.raises(ValueError):
        index_from_rows([{"chunk_id": "c1", "topic_id": 1, "title": "T", "text": "x"}])


def test_end_to_end_search_returns_the_relevant_topic():
    from salud_rag.retrieval.search import index_from_rows

    rows = [
        {
            "chunk_id": "migrana",
            "topic_id": 1,
            "title": "Migraña",
            "text": "Dolor de cabeza recurrente",
            "url": "u1",
            "embedding": [0.98, 0.17, 0.0],
        },
        {
            "chunk_id": "asma",
            "topic_id": 2,
            "title": "Asma",
            "text": "Dificultad para respirar",
            "url": "u2",
            "embedding": [0.0, 0.17, 0.98],
        },
    ]

    results = search([1.0, 0.0, 0.0], index_from_rows(rows), top_k=1)

    assert results[0].chunk_id == "migrana"
    assert results[0].title == "Migraña"
