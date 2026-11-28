# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Embed Spanish chunks
# MAGIC
# MAGIC Embeds `workspace.salud_rag.medlineplus_chunks` with
# MAGIC `intfloat/multilingual-e5-small` (384 dimensions) and stores the vectors in
# MAGIC `workspace.salud_rag.medlineplus_chunk_embeddings`.
# MAGIC
# MAGIC **Prefixes matter.** multilingual-e5 expects `passage: ` for indexed text and
# MAGIC `query: ` for search input. Both come from
# MAGIC `salud_rag.retrieval.embeddings`, so the model and the query path can never
# MAGIC disagree.
# MAGIC
# MAGIC **Batches.** The corpus is about 3,935 chunks. Encoding runs in bounded
# MAGIC batches to keep memory flat on serverless compute.
# MAGIC
# MAGIC **Source: MedlinePlus, National Library of Medicine.** Not medical advice.

# COMMAND ----------

# MAGIC %pip install --quiet "sentence-transformers>=3.0"

# COMMAND ----------

# `restartPython` wipes every Python variable, so configuration and imports must
# come *after* this cell or they will be undefined further down.
dbutils.library.restartPython()  # noqa: F821  (Databricks runtime global)

# COMMAND ----------

CATALOG = "workspace"
SCHEMA = "salud_rag"
CHUNKS_TABLE = f"{CATALOG}.{SCHEMA}.medlineplus_chunks"
TABLE = f"{CATALOG}.{SCHEMA}.medlineplus_chunk_embeddings"
BATCH_SIZE = 128

# COMMAND ----------

import datetime
import os
import sys

from pyspark.sql.types import (
    ArrayType,
    DateType,
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# In a Databricks Git folder the working directory is the notebook's own directory.
sys.path.insert(0, os.path.abspath("../src"))

from salud_rag.ingest.medlineplus import ATTRIBUTION
from salud_rag.retrieval.embeddings import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    format_passage,
    normalize_vector,
)

# COMMAND ----------

chunks = [
    row.asDict()
    for row in spark.table(CHUNKS_TABLE)  # pyright: ignore[reportUndefinedVariable]
    .select(
        "chunk_id",
        "topic_id",
        "chunk_index",
        "chunk_version",
        "language",
        "title",
        "url",
        "text",
        "word_count",
        "file_date",
        "source_url",
        "source_file",
        "source_sha256",
    )
    .orderBy("topic_id", "chunk_index")
    .collect()
]

if not chunks:
    raise ValueError(f"No chunks in {CHUNKS_TABLE}; run notebook 03 first")

print(f"Chunks to embed: {len(chunks)}")
print(f"Model: {EMBEDDING_MODEL} ({EMBEDDING_DIMENSIONS} dimensions)")
print(f"Batch size: {BATCH_SIZE}")

# COMMAND ----------

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(EMBEDDING_MODEL)

# Prefix every chunk; `format_passage` also collapses whitespace and rejects empties.
passages = [format_passage(str(chunk["text"])) for chunk in chunks]

vectors = model.encode(
    passages,
    batch_size=BATCH_SIZE,
    normalize_embeddings=True,  # cosine similarity becomes a plain dot product
    show_progress_bar=True,
    convert_to_numpy=True,
)

print(f"Encoded shape: {vectors.shape}")

# COMMAND ----------

EMBEDDING_SCHEMA = StructType(
    [
        StructField("chunk_id", StringType(), nullable=False),
        StructField("topic_id", IntegerType(), nullable=False),
        StructField("chunk_index", IntegerType(), nullable=False),
        StructField("chunk_version", StringType(), nullable=False),
        StructField("language", StringType(), nullable=False),
        StructField("title", StringType(), nullable=False),
        StructField("url", StringType(), nullable=False),
        StructField("text", StringType(), nullable=False),
        StructField("embedding", ArrayType(FloatType(), containsNull=False), nullable=False),
        StructField("embedding_model", StringType(), nullable=False),
        StructField("embedding_dimensions", IntegerType(), nullable=False),
        StructField("file_date", DateType(), nullable=False),
        StructField("source_url", StringType(), nullable=False),
        StructField("source_file", StringType(), nullable=False),
        StructField("source_sha256", StringType(), nullable=False),
        StructField("attribution", StringType(), nullable=False),
        StructField("embedded_at", TimestampType(), nullable=False),
    ]
)

embedded_at = datetime.datetime.now(datetime.UTC)  # one value per run

rows = [
    {
        "chunk_id": chunk["chunk_id"],
        "topic_id": chunk["topic_id"],
        "chunk_index": chunk["chunk_index"],
        "chunk_version": chunk["chunk_version"],
        "language": chunk["language"],
        "title": chunk["title"],
        "url": chunk["url"],
        "text": chunk["text"],
        # Store L2-normalized vectors so search can use a dot product.
        "embedding": [float(value) for value in normalize_vector(list(vector))],
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "file_date": chunk["file_date"],
        "source_url": chunk["source_url"],
        "source_file": chunk["source_file"],
        "source_sha256": chunk["source_sha256"],
        "attribution": ATTRIBUTION,
        "embedded_at": embedded_at,
    }
    for chunk, vector in zip(chunks, vectors, strict=True)
]

df = spark.createDataFrame(rows, schema=EMBEDDING_SCHEMA)  # pyright: ignore[reportUndefinedVariable]
print(f"Rows built: {len(rows)}")

# COMMAND ----------

# Validate before writing, so a bad run never replaces a good table.
if len(rows) != len(chunks):
    raise ValueError(f"Expected {len(chunks)} rows, got {len(rows)}")

chunk_ids = [row["chunk_id"] for row in rows]
if len(set(chunk_ids)) != len(chunk_ids):
    raise ValueError("Duplicate chunk_id")

if any(len(row["embedding"]) != EMBEDDING_DIMENSIONS for row in rows):
    raise ValueError("Found an embedding with the wrong number of dimensions")

if any(all(value == 0.0 for value in row["embedding"]) for row in rows):
    raise ValueError("Found an all-zero embedding")

# Unit length proves normalization actually ran.
norms = [sum(value * value for value in row["embedding"]) ** 0.5 for row in rows]
if any(abs(norm - 1.0) > 1e-3 for norm in norms):
    raise ValueError(
        f"Found a non-normalized embedding (min {min(norms):.4f}, max {max(norms):.4f})"
    )

if df.count() != len(rows):
    raise ValueError("DataFrame row count differs from the embeddings built")

print(f"Validation passed: {len(rows)} embeddings, norms within 1e-3 of 1.0")

# COMMAND ----------

df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(TABLE)

table_comment = (
    f"MedlinePlus chunk embeddings from {EMBEDDING_MODEL} "
    f"({EMBEDDING_DIMENSIONS} dimensions, L2-normalized, 'passage: ' prefixed), "
    f"one row per chunk. {ATTRIBUTION}. Not medical advice."
)
escaped_comment = table_comment.replace("\\", "\\\\").replace("'", "\\'")  # Databricks SQL
spark.sql(f"COMMENT ON TABLE {TABLE} IS '{escaped_comment}'")  # pyright: ignore[reportUndefinedVariable]

# COMMAND ----------

stored = spark.table(TABLE)  # pyright: ignore[reportUndefinedVariable]

assert stored.count() == len(rows), "Stored row count differs from the embeddings written"
assert stored.select("chunk_id").distinct().count() == len(rows), "Stored chunk_id is not unique"

display(  # pyright: ignore[reportUndefinedVariable]
    stored.select("topic_id", "chunk_index", "title", "embedding_dimensions").limit(5)
)

latest_version = spark.sql(f"DESCRIBE HISTORY {TABLE}").agg({"version": "max"}).first()[0]  # pyright: ignore[reportUndefinedVariable]
print(f"{TABLE}: latest Delta version {latest_version}")
print(f"Rows: {stored.count()} | distinct topics: {stored.select('topic_id').distinct().count()}")
