# salud-rag

Spanish informational health assistant built on retrieval-augmented generation
(RAG). It answers general health questions using only public source documents,
cites every source, and abstains when the evidence is insufficient.

> **Not medical advice.** This project provides general information for
> educational purposes. It does not diagnose, recommend treatments, or replace a
> healthcare professional. In an emergency, contact your local emergency number.

## Status

Work in progress. See [`odd/tasks/salud-rag.md`](odd/tasks/salud-rag.md) for the
plan and progress.

## Stack

- **Data and ML platform:** Databricks (Delta tables, Unity Catalog, MLflow)
- **Models:** open models served through Databricks Unity Gateway
  (Qwen3 Next for generation, GPT OSS 120B as evaluation judge)
- **Embeddings:** `intfloat/multilingual-e5-small`
- **API:** FastAPI

## Sources

Health content comes from [MedlinePlus](https://medlineplus.gov/) (U.S.
National Library of Medicine). Only public-domain material is used.

## Data ingestion

Clone this repository as a Databricks Git folder, open
[`notebooks/01_download_medlineplus.py`](notebooks/01_download_medlineplus.py),
and run all cells on serverless compute. The latest health topics XML lands in
the Unity Catalog volume `/Volumes/workspace/salud_rag/raw/medlineplus/`, next
to a manifest that records the source URL, file date, and SHA-256 checksum.
Re-running skips the download when that day's file and manifest already exist.

Then run [`notebooks/02_parse_medlineplus.py`](notebooks/02_parse_medlineplus.py).
It parses the latest XML into the Delta table
`workspace.salud_rag.medlineplus_topics`, one row per health topic. Both Spanish
and English topics are stored; Spanish is the language used for retrieval. Only
MedlinePlus-authored summaries are kept (as HTML and plain text); third-party
site links are dropped. Lineage columns (source URL and file, file date, SHA-256,
license, attribution, ingestion time) trace every row back to its download.

## Chunking

Run [`notebooks/03_chunk_medlineplus.py`](notebooks/03_chunk_medlineplus.py) to
split the Spanish summaries into fixed-size overlapping word windows. Strategy
`v1-fixed-words`: 130 words per chunk with 20 words of overlap, recorded in the
`chunk_version` column so later strategies can be compared on the same table.
The result is `workspace.salud_rag.medlineplus_chunks`, one row per chunk, with
`chunk_id`, `chunk_index`, `word_count`, the topic title and URL for citation,
and the same lineage columns as the topic table. The notebook validates before
writing: chunk ids are unique, no chunk is empty or over budget, and the first
and last summary word of every topic survive chunking.

## Embeddings and retrieval

Run [`notebooks/04_embed_chunks.py`](notebooks/04_embed_chunks.py) to encode the
chunks with `intfloat/multilingual-e5-small` (384 dimensions) in batches and
write `workspace.salud_rag.medlineplus_chunk_embeddings`. Vectors are stored
L2-normalized, so ranking is a dot product.

Search lives in `src/salud_rag/retrieval/` and needs no vector database: an
exhaustive cosine scan ranks the full corpus in about 160 ms.

```python
from salud_rag.retrieval.embeddings import format_query
from salud_rag.retrieval.search import index_from_rows, search

# `rows` are embedding-table rows; `model` is the sentence-transformers model.
query_vector = model.encode(format_query("¿Qué es la migraña?"), normalize_embeddings=True)
results = search(query_vector, index_from_rows(rows), top_k=5)
for hit in results:
    print(hit.score, hit.title, hit.url)
```

The `passage: ` and `query: ` prefixes are applied by
`salud_rag.retrieval.embeddings` so indexing and querying can never disagree;
using the same prefix for both silently degrades retrieval.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # install dependencies
uv run pytest                            # run tests
uv run ruff check .                      # lint
uv run ruff format --check .             # formatting
uv run uvicorn --app-dir src salud_rag.api:app --reload  # run the API locally
PYTHONPATH=src uv run <script>           # ad-hoc scripts importing salud_rag
```

`--app-dir src` (and `PYTHONPATH=src` for scripts) is required because the
virtualenv in this repository does not process `.pth` files, so the editable
install is not added to `sys.path`. Pytest handles this through
`pythonpath = ["src"]` in `pyproject.toml`.
