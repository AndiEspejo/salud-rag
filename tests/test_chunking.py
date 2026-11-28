import pytest

from salud_rag.ingest.chunking import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_VERSION,
    CHUNK_WORDS,
    Chunk,
    chunk_text,
    chunk_topic,
)


def _topic(**overrides):
    values = {
        "topic_id": 2238,
        "language": "Spanish",
        "title": "Aborto",
        "url": "https://medlineplus.gov/spanish/abortion.html",
        "summary_text": " ".join(f"palabra{i}" for i in range(10)),
    }
    values.update(overrides)
    return values


def test_short_text_yields_a_single_chunk_with_its_full_word_count():
    chunks = chunk_text(" ".join(f"w{i}" for i in range(10)), words=50, overlap=10)

    assert chunks == [" ".join(f"w{i}" for i in range(10))]


def test_long_text_is_split_into_windows_of_the_word_budget():
    words = [f"w{i}" for i in range(120)]

    chunks = chunk_text(" ".join(words), words=50, overlap=10)

    assert len(chunks) == 3
    assert chunks[0].split() == words[:50]
    assert chunks[1].split() == words[40:90]
    assert chunks[2].split() == words[80:120]


def test_consecutive_chunks_overlap_by_the_requested_number_of_words():
    words = [f"w{i}" for i in range(120)]

    chunks = chunk_text(" ".join(words), words=50, overlap=10)

    for previous, following in zip(chunks, chunks[1:], strict=False):
        assert previous.split()[-10:] == following.split()[:10]


def test_final_window_is_kept_when_it_adds_new_words():
    words = [f"w{i}" for i in range(100)]

    chunks = chunk_text(" ".join(words), words=50, overlap=10)

    # Windows start at 0, 40 and 80: the last adds 20 new words, so it is kept.
    assert len(chunks) == 3
    assert chunks[-1].split()[-1] == "w99"
    for previous, following in zip(chunks, chunks[1:], strict=False):
        assert set(following.split()) - set(previous.split()), (
            "no window may repeat only seen words"
        )


def test_no_words_are_lost_across_chunks():
    words = [f"w{i}" for i in range(97)]

    chunks = chunk_text(" ".join(words), words=30, overlap=5)

    covered = {word for chunk in chunks for word in chunk.split()}
    assert covered == set(words)
    assert chunks[0].split()[0] == "w0" and chunks[-1].split()[-1] == "w96"


def test_blank_lines_and_repeated_whitespace_are_collapsed():
    text = "primera   linea\n\nsegunda\tlinea\n"

    assert chunk_text(text, words=50, overlap=10) == ["primera linea segunda linea"]


def test_whitespace_only_text_produces_no_chunks():
    assert chunk_text("   \n\t\n ", words=50, overlap=10) == []


@pytest.mark.parametrize(
    ("words", "overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_window_arguments_are_rejected(words, overlap):
    with pytest.raises(ValueError):
        chunk_text("uno dos tres", words=words, overlap=overlap)


def test_defaults_come_from_the_module_constants():
    words = [f"w{i}" for i in range(CHUNK_WORDS + 5)]

    chunks = chunk_text(" ".join(words))

    assert len(chunks) == 2
    assert chunks[1].split()[0] == f"w{CHUNK_WORDS - CHUNK_OVERLAP_WORDS}"


def test_chunk_topic_carries_topic_metadata_and_sequential_index():
    topic = _topic(summary_text=" ".join(f"w{i}" for i in range(120)))

    chunks = chunk_topic(topic, words=50, overlap=10)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]
    assert all(isinstance(chunk, Chunk) for chunk in chunks)
    assert chunks[0].topic_id == 2238
    assert chunks[0].language == "Spanish"
    assert chunks[0].title == "Aborto"
    assert chunks[0].url == "https://medlineplus.gov/spanish/abortion.html"


def test_chunk_id_is_deterministic_and_unique_per_index():
    topic = _topic(summary_text=" ".join(f"w{i}" for i in range(120)))

    first = chunk_topic(topic, words=50, overlap=10)
    again = chunk_topic(topic, words=50, overlap=10)

    ids = [chunk.chunk_id for chunk in first]
    assert ids == [chunk.chunk_id for chunk in again]
    assert len(set(ids)) == len(ids)
    assert ids[0] != chunk_topic(_topic(topic_id=999), words=50, overlap=10)[0].chunk_id


def test_chunk_records_the_version_label_of_the_applied_strategy():
    chunks = chunk_topic(_topic(), words=50, overlap=10)

    assert CHUNK_VERSION == "v1-fixed-words"
    assert chunks[0].chunk_version == CHUNK_VERSION


def test_chunk_topic_extends_the_title_with_the_topic_text():
    topic = _topic(summary_text="texto del resumen")

    chunk = chunk_topic(topic, words=50, overlap=10)[0]

    assert chunk.title == "Aborto"
    assert chunk.text == "texto del resumen"


def test_topic_without_usable_text_yields_no_chunks():
    assert chunk_topic(_topic(summary_text=" \n "), words=50, overlap=10) == []


def test_chunk_topic_accepts_a_parser_topic_dataclass(tmp_path):
    from pathlib import Path

    from salud_rag.ingest.medlineplus_topics import parse_topics

    fixture = Path(__file__).parent / "fixtures" / "medlineplus_topics_sample.xml"
    topics = parse_topics(fixture).topics
    spanish = next(topic for topic in topics if topic.language == "Spanish")

    chunks = chunk_topic(spanish)

    assert chunks, "a parsed topic with a summary must yield chunks"
    assert chunks[0].topic_id == spanish.topic_id
    assert chunks[0].title == spanish.title
    assert chunks[0].url == spanish.url
    assert sum(chunk.word_count for chunk in chunks) >= len(spanish.summary_text.split())


def test_chunk_topic_rejects_a_record_without_a_summary_text():
    with pytest.raises(KeyError):
        chunk_topic({"topic_id": 1, "language": "Spanish", "title": "X", "url": "u"})
