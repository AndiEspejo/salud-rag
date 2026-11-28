# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Chunk MedlinePlus health topics
# MAGIC
# MAGIC Reads `workspace.salud_rag.medlineplus_topics`, splits each MedlinePlus-authored Spanish
# MAGIC summary into fixed-size overlapping word windows, and writes a versioned chunk table.
# MAGIC
# MAGIC **Chunk strategy:** `v1-fixed-words` — 130-word windows with 20 words of overlap, applied
# MAGIC to the parser's plain text (`summary_text`). Only Spanish topics are chunked, because
# MAGIC Spanish is the retrieval language.
# MAGIC
# MAGIC **Source: MedlinePlus, National Library of Medicine.** Only the MedlinePlus-authored topic
# MAGIC summaries are chunked. Third-party site content is never present in the source table.
# MAGIC
# MAGIC **Not medical advice.** This project provides general information for educational
# MAGIC purposes only.

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "salud_rag"
SOURCE_TABLE = f"{CATALOG}.{SCHEMA}.medlineplus_topics"
TABLE = f"{CATALOG}.{SCHEMA}.medlineplus_chunks"
RETRIEVAL_LANGUAGE = "Spanish"

# COMMAND ----------

import collections
import datetime
import os
import sys

from pyspark.sql.types import (
    DateType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# In a Databricks Git folder the working directory is the notebook's own directory.
sys.path.insert(0, os.path.abspath("../src"))

from salud_rag.ingest.chunking import CHUNK_OVERLAP_WORDS, CHUNK_VERSION, CHUNK_WORDS, chunk_topic
from salud_rag.ingest.medlineplus import ATTRIBUTION
from salud_rag.ingest.medlineplus_topics import LICENSE

# COMMAND ----------

# `spark` is a Databricks runtime global.
source = spark.table(SOURCE_TABLE)  # pyright: ignore[reportUndefinedVariable]

topics = [
    row.asDict()
    for row in source.where(f"language = '{RETRIEVAL_LANGUAGE}'")
    .select(
        "topic_id",
        "language",
        "title",
        "url",
        "summary_text",
        "file_date",
        "source_url",
        "source_file",
        "source_sha256",
    )
    .collect()
]

print(f"Source table: {SOURCE_TABLE}")
print(f"Spanish topics read: {len(topics)}")
print(f"Chunk strategy: {CHUNK_VERSION} ({CHUNK_WORDS} words, {CHUNK_OVERLAP_WORDS} overlap)")

# COMMAND ----------

CHUNK_SCHEMA = StructType(
    [
        StructField("chunk_id", StringType(), nullable=False),
        StructField("topic_id", IntegerType(), nullable=False),
        StructField("chunk_index", IntegerType(), nullable=False),
        StructField("chunk_version", StringType(), nullable=False),
        StructField("language", StringType(), nullable=False),
        StructField("title", StringType(), nullable=False),
        StructField("url", StringType(), nullable=False),
        StructField("text", StringType(), nullable=False),
        StructField("word_count", IntegerType(), nullable=False),
        StructField("file_date", DateType(), nullable=False),
        StructField("source_url", StringType(), nullable=False),
        StructField("source_file", StringType(), nullable=False),
        StructField("source_sha256", StringType(), nullable=False),
        StructField("license", StringType(), nullable=False),
        StructField("attribution", StringType(), nullable=False),
        StructField("chunked_at", TimestampType(), nullable=False),
    ]
)

chunked_at = datetime.datetime.now(datetime.UTC)  # one value per run

rows = []
for topic in topics:
    for chunk in chunk_topic(topic):
        rows.append(
            {
                "chunk_id": chunk.chunk_id,
                "topic_id": chunk.topic_id,
                "chunk_index": chunk.chunk_index,
                "chunk_version": chunk.chunk_version,
                "language": chunk.language,
                "title": chunk.title,
                "url": chunk.url,
                "text": chunk.text,
                "word_count": chunk.word_count,
                "file_date": topic["file_date"],
                "source_url": topic["source_url"],
                "source_file": topic["source_file"],
                "source_sha256": topic["source_sha256"],
                "license": LICENSE,
                "attribution": ATTRIBUTION,
                "chunked_at": chunked_at,
            }
        )

df = spark.createDataFrame(rows, schema=CHUNK_SCHEMA)  # pyright: ignore[reportUndefinedVariable]
print(f"Chunks produced: {len(rows)} from {len(topics)} topics")
per_topic = collections.Counter(row["topic_id"] for row in rows)
print(f"  topics with 1 chunk: {sum(1 for n in per_topic.values() if n == 1)}")
print(f"  max chunks per topic: {max(per_topic.values()) if per_topic else 0}")

# COMMAND ----------

# Validate before writing, so bad data never replaces the existing good table.
if not topics:
    raise ValueError(f"No {RETRIEVAL_LANGUAGE} topics in {SOURCE_TABLE}")
if not rows:
    raise ValueError("Chunking produced no rows")

chunk_ids = [row["chunk_id"] for row in rows]
if len(set(chunk_ids)) != len(chunk_ids):
    raise ValueError("Duplicate chunk_id")

topics_without_chunks = sorted({topic["topic_id"] for topic in topics} - set(per_topic))
if topics_without_chunks:
    raise ValueError(f"Topics produced no chunks: {topics_without_chunks[:10]}")

if any(not row["text"].strip() for row in rows):
    raise ValueError("Found empty chunk text")
if any(row["word_count"] <= 0 or row["word_count"] > CHUNK_WORDS for row in rows):
    raise ValueError(f"Found a chunk outside 1..{CHUNK_WORDS} words")
if any(row["chunk_version"] != CHUNK_VERSION for row in rows):
    raise ValueError("Found a chunk with an unexpected chunk_version")

# Every summary word must survive chunking: overlap may repeat words, never drop them.
rows_by_topic: dict[int, list[dict]] = collections.defaultdict(list)
for row in rows:
    rows_by_topic[row["topic_id"]].append(row)

for topic in topics:
    summary_words = str(topic["summary_text"]).split()
    topic_rows = rows_by_topic[topic["topic_id"]]
    if summary_words[0] != topic_rows[0]["text"].split()[0]:
        raise ValueError(f"Topic {topic['topic_id']}: first word lost")
    if summary_words[-1] != topic_rows[-1]["text"].split()[-1]:
        raise ValueError(f"Topic {topic['topic_id']}: last word lost")

if df.count() != len(rows):
    raise ValueError("DataFrame row count differs from the chunks built")

print(f"Validation passed: {len(rows)} chunks across {len(topics)} topics")

# COMMAND ----------

df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(TABLE)

table_comment = (
    f"MedlinePlus health topics chunked for retrieval (strategy {CHUNK_VERSION}: "
    f"{CHUNK_WORDS} words, {CHUNK_OVERLAP_WORDS} overlap), one row per chunk with topic lineage. "
    f"{ATTRIBUTION}. Not medical advice."
)
escaped_comment = table_comment.replace("\\", "\\\\").replace("'", "\\'")  # Databricks SQL
spark.sql(f"COMMENT ON TABLE {TABLE} IS '{escaped_comment}'")  # pyright: ignore[reportUndefinedVariable]

# COMMAND ----------

stored = spark.table(TABLE)  # pyright: ignore[reportUndefinedVariable]

assert stored.count() == len(rows), "Stored row count differs from the chunks written"
assert stored.select("chunk_id").distinct().count() == len(rows), "Stored chunk_id is not unique"

display(  # pyright: ignore[reportUndefinedVariable]
    stored.select("topic_id", "chunk_index", "word_count", "title")
    .orderBy("topic_id", "chunk_index")
    .limit(10)
)

latest_version = spark.sql(f"DESCRIBE HISTORY {TABLE}").agg({"version": "max"}).first()[0]  # pyright: ignore[reportUndefinedVariable]
print(f"{TABLE}: latest Delta version {latest_version}")
print(f"Rows: {stored.count()} | distinct topics: {stored.select('topic_id').distinct().count()}")
