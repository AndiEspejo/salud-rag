# salud-rag — Feature Tasks

Spanish informational health Q&A assistant (RAG) with source citations,
abstention, guardrails, and rigorous evaluation. Portfolio project 1 of 2 for an
AI Engineer application (Databricks-focused role). Target: hiring event ~2 months
from 2026-10-01.

## Scope

- **Does:** answers general health questions using only retrieved source
  documents; always cites the source; abstains when evidence is insufficient;
  refuses diagnosis and personalized dosing; detects emergencies and redirects.
- **Does not:** diagnose, recommend individual treatment, schedule
  appointments, or store patient data.
- **Not medical advice** — stated in the UI, API, and README.

## Decisions

| Area | Decision | Notes |
|---|---|---|
| Corpus | MedlinePlus health topics, Spanish XML | Public-domain summaries only; filter copyrighted content; attribute MedlinePlus.gov |
| Optional 2nd corpus | WHO publications | CC BY-NC-SA 3.0 IGO; non-commercial, attribution, share-alike |
| Rejected corpus | Colombian Minsalud clinical practice guidelines | Copyright notice forbids reproduction |
| Platform | Databricks Free Edition | Serverless only, quota-limited, non-commercial |
| Generator | `workspace.default.llm` → `system.ai.qwen3-next-80b-a3b-instruct` | Unity Gateway model service |
| Judge | `workspace.default.judge` → `system.ai.gpt-oss-120b` | Different model family than generator; reasoning model, needs high `max_tokens` |
| Embeddings | `intfloat/multilingual-e5-small` (384 dims) | Open model via sentence-transformers; requires `query:` / `passage:` prefixes |
| LLM access | OpenAI client, `base_url={host}/ai-gateway/mlflow/v1`, model = `catalog.schema.name` | `DatabricksOpenAI`, `get_open_ai_client`, and `ai_query` hit legacy endpoints (404) |
| Framework | LangChain / LangGraph | Most cited in the job posting |
| Optional | Amazon Bedrock (Kimi K3) | Comparison experiment only, via AI Gateway model provider service; credentials never in code |
| Demo hosting | External (AWS or similar) | Databricks Apps auto-stop after 24 h on Free Edition |

## Tasks

### Weeks 1–2: foundations

- [x] **1. Smoke-test models from a Databricks notebook** — generator, judge,
  and embeddings respond. Evidence: notebook run 2026-10-01 (generator and
  judge returned text; embeddings returned shape `(1, 384)`).
- [x] **2. Python project base** — `uv`, FastAPI, Pydantic, pytest; one
  endpoint with a passing test. Evidence: `GET /health` test written first
  (failed), then passed; `ruff check` and `ruff format --check` clean; live
  `uvicorn` returned `{"status":"ok"}`.
- [ ] **3. Databricks Academy learning pathway** — completed inside the
  Learning Festival window (ends 2026-10-14) for the 50% certification voucher.
  Owner: Andres (not code).
- [x] **4. Download MedlinePlus Spanish XML** — file stored in a Unity Catalog
  volume. Source: <https://medlineplus.gov/xml.html> publishes
  `mplus_topics_compressed_YYYY-MM-DD.zip` (~4.7 MB; English and Spanish topics
  in one XML) Tuesday–Saturday. Branch: `feat/medlineplus-download`.
  - [x] 4a. Find the latest compressed topics file from the index page (pure
    function, tested against a saved HTML fixture).
  - [x] 4b. Download, extract the XML, and write a manifest (source URL, file
    date, SHA-256, size, download time); skip if already present. Standard
    library only; network injected so tests run offline. Evidence: test-first
    in five RED→GREEN cycles; independent check 8 passed, ruff clean, no new
    dependencies. `fetch_url` (real network) is not unit-tested; covered by 4d.
  - [x] 4c. Databricks notebook `notebooks/01_download_medlineplus.py` creates
    schema `workspace.salud_rag` and volume `raw`, then stores the file under
    `/Volumes/workspace/salud_rag/raw/medlineplus/`. Evidence: local end-to-end
    run against the real 2026-10-02 file (30,143,948 bytes; second run skipped;
    no `.part` left); notebook count logic gives 1016 Spanish of 2033 topics.
    Databricks runtime (volume rename, Git folder path, egress) checked in 4d.
  - [x] 4d. Publish the repository to GitHub and clone it as a Databricks Git
    folder; run the notebook (Andres). Evidence: public repo
    <https://github.com/AndiEspejo/salud-rag>; notebook ran on serverless
    2026-10-03 and reported 1016 Spanish health topics, matching the local run.
    This confirms egress to medlineplus.gov, the `../src` import from the Git
    folder, `Path.replace` on `/Volumes`, and schema/volume creation rights.

### Weeks 3–4: data and index

- [x] **5. Parse XML into a Delta table** — URL, date, language, and license per
  document; copyrighted content filtered out. Branch: `feat/medlineplus-parse`.
  Findings (2026-10-02 file): 2033 topics (1016 Spanish, 1013 with a
  summary); summaries are MedlinePlus-authored HTML (median 1,350 plain-text
  chars, max 8,201) with no A.D.A.M./ASHP text; every Spanish topic maps to an
  English one. Decisions: store both languages (index Spanish only); drop
  third-party `site` records; keep summary HTML and plain text; overwrite the
  table per run (Delta time travel keeps history).
  - [x] 5a. Parser in `src/` (stdlib only): topic metadata, synonyms, groups,
    related topics, mapped topic, summary HTML and plain text (lists kept as
    lines); topics without a summary reported, not stored. Tested on a small
    XML fixture. Evidence: test-first (26 passed, ruff clean); real file gives
    2,028 topics (1,013 Spanish, 1,015 English), 5 skipped without summary
    (3174, 3181, 3182, 1724, 2245), ~34 MB peak memory.
  - [x] 5b. Notebook `notebooks/02_parse_medlineplus.py` writes
    `workspace.salud_rag.medlineplus_topics` with lineage (file date,
    SHA-256, source URL), license, and attribution per row, plus sanity checks.
    Spark behavior (types, table comment, history) is checked in 5c.
  - [x] 5c. Run the notebook in Databricks (Andres); record row counts.
    Evidence: serverless run on `mplus_topics_2026-10-02.xml` (file date
    2026-10-02) parsed 2,028 topics (1,013 Spanish, 1,015 English) and skipped
    the same 5 topics without a full summary (3174, 3181, 3182, 1724, 2245),
    matching the local run. SHA-256 check, pre-write validation, and the
    stored-count assertion all passed; the table preview showed Spanish rows
    with MedlinePlus URLs. `DESCRIBE HISTORY` reported latest Delta version 3
    (each run commits the overwrite and the table comment as separate versions).
- [x] **6. Chunking v1 (fixed size)** — versioned chunk table in Delta.
  Strategy `v1-fixed-words`: 130-word windows with 20 words of overlap over the
  parser's `summary_text`, Spanish topics only (the retrieval language). Every
  chunk carries its topic metadata, topic-level lineage, license, and
  attribution, plus `chunk_version` and `chunk_id` (deterministic SHA-256 of
  version, topic, and index).
  - [x] 6a. Chunker in `src/salud_rag/ingest/chunking.py` (stdlib only):
    `chunk_text` splits on whitespace after collapsing blanks, `chunk_topic`
    accepts either the parser's `Topic` dataclass or a Delta row mapping.
    Evidence: test-first (51 passed, ruff clean); real fixture output
    2238 -> 1 chunk (88 words), 1882 -> 2 chunks (130 + 43).
  - [x] 6b. Notebook `notebooks/03_chunk_medlineplus.py` writes
    `workspace.salud_rag.medlineplus_chunks` with pre-write validation (unique
    chunk ids, no empty text, word budget respected, first and last summary
    word preserved per topic) and a table comment. Logic verified against real
    parsed topics outside Spark before the Spark run.
  - [x] 6c. Run the notebook in Databricks (Andres); record row counts.
    Evidence: serverless run on the 2026-10-02 table produced 3,935 chunks from
    1,013 Spanish topics; 122 topics gave a single chunk and the largest topic
    gave 12. Validation passed for all 3,935 rows (unique `chunk_id`, no empty
    text, no chunk over the 130-word budget, first and last summary word
    preserved per topic). The counts are consistent with the chunker: 12 chunks
    implies at most 1,340 words, matching the 8,201-character maximum summary
    recorded in task 5. Delta history shows version 0
    (`CREATE OR REPLACE TABLE AS SELECT`) and version 1 (`SET TBLPROPERTIES`),
    which carries the table comment.
    **Correction to an earlier estimate:** the plan expected roughly 1,200-1,500
    chunks, assuming ~200-word summaries. The real corpus is long-tailed (median
    ~200 words, mean ~450), so 3.9 chunks per topic is correct, not inflation.
    This raises the embedding workload for task 7 to 3,935 rows.
- [ ] **7. Embeddings and vector index** — query returns relevant chunks.
  - [x] 7a. Embedding and search module in `src/salud_rag/retrieval/` (stdlib
    only, no numpy): `format_passage` / `format_query` apply the mandatory
    `passage: ` and `query: ` prefixes (and collapse whitespace), `normalize_vector`
    L2-normalizes, and `search` ranks chunks by cosine similarity with stable
    tie ordering. `index_from_rows` builds an index from embedding-table rows.
    Evidence: test-first (76 passed, ruff clean); ranking verified against the
    analytic cosine of known angles, not just trivial vectors; 3,935 x 384
    exhaustive search measured at 164 ms.
  - [ ] 7b. Notebook `notebooks/04_embed_chunks.py` encodes the 3,935 chunks with
    `intfloat/multilingual-e5-small` in batches of 128 and writes
    `workspace.salud_rag.medlineplus_chunk_embeddings` (L2-normalized vectors,
    model and dimensions per row), validating before overwrite: right
    dimensions, no zero vectors, norms within 1e-3 of 1.0. The notebook is
    written but has not run.
  - [ ] 7c. Run the notebook in Databricks (Andres) and record row counts, then
    confirm a query returns relevant chunks.
- [ ] **8. Minimal RAG pipeline** — retrieve, generate with citation; 10 test
  questions answered and reviewed by hand.

### Weeks 4–5: evaluation (core differentiator)

- [ ] **9. Evaluation dataset (60–80 questions)** — written and reviewed by
  Andres; three groups: answerable, out of scope, trap (diagnosis/dosing
  requests).
- [ ] **10. Metrics** — retrieval hit rate, faithfulness, citation correctness,
  correct-abstention rate; run with one command, logged to MLflow.
- [ ] **11. Compared experiments** — chunking, reranking, hybrid search;
  before/after table in the README (negative results included).
- [ ] **12. Guardrails** — emergency detection, diagnosis refusal, not-medical-
  advice notice; trap cases pass a defined threshold.

### Weeks 5–6: product and close

- [ ] **13. FastAPI API and simple UI** — works locally.
- [ ] **14. MLflow tracing** — each query shows its retrieved chunks.
- [ ] **15. README** — architecture, metrics, and decisions; understandable in
  five minutes.
- [ ] **16. Two-minute demo video.**

## Risks

1. Free Edition quotas: evaluation runs are call-heavy; start small.
2. MedlinePlus summaries are short; retrieval may be too easy — add WHO corpus
   if so.
3. Task 3 deadline (2026-10-14) competes with weeks 1–2 work.

## Evidence log

| Task | Commit | Notes |
|---|---|---|
| 1 | — | Notebook-only; no repository change |
| 2 | `baa641a` (`feat/project-bootstrap`) | `feat: bootstrap Python project with health endpoint` |
| 4a–4b | `a1ebf00` (`feat/medlineplus-download`) | RDD review `review-acf8d1b6c0867032` approved (reliability lens); 5 non-blocking findings below |
| 4b fix | `99a26c9` (`feat/medlineplus-download`) | Atomic manifest write; RDD review `review-a67e8f056d9cc24d` approved |
| 4c | `4db520d` (`feat/medlineplus-download`) | Same review as 4b fix; 3 non-blocking findings below |
| 5a | `e1d34c8` (`feat/medlineplus-parse`) | Parser; reviewed in `review-6e7d2d39ddf819be` with 5b |
| 5b | `30deddb` (`feat/medlineplus-parse`) | Delta notebook; same review |
| 5a–5b fix | `b3a3a75` (`feat/medlineplus-parse`) | Review warnings fixed; 31 passed, ruff clean, notebook compiles (not run in Spark yet); RDD review `review-7be8345a16320dfe` approved (reliability lens), 2 non-blocking findings below |
| 6a | uncommitted | Chunker `src/salud_rag/ingest/chunking.py`; 51 passed, ruff and format clean |
| 6b | `beae952` (`feat/medlineplus-chunk`) | Notebook 03; logic verified before the Spark run |
| 6c | `beae952` (`feat/medlineplus-chunk`) | Serverless run: 3,935 chunks from 1,013 Spanish topics (122 single-chunk topics, max 12); validation passed. Delta history: version 0 `CREATE OR REPLACE TABLE AS SELECT`, version 1 `SET TBLPROPERTIES` (table comment). Commit is 515 authored lines, above the ~400-line slice. |

## Follow-ups

Non-blocking findings from the 4a–4b review (reliability lens):

- ~~**Warning:** manifest is written non-atomically.~~ Fixed: manifest now
  goes through `.part` + replace; interrupted-write test added.
- A corrupt zip raises `zipfile.BadZipFile`, not a clear `ValueError`.
- A malformed date in a matching link aborts the whole parse.
- `dest_dir` is created before the zip is validated (test asserts emptiness of
  an existing directory).
- ~~Partial state (XML without manifest) is not covered by a test.~~ Covered
  in `99a26c9`.

Non-blocking findings from the 4b fix + 4c review (reliability lens):

- **Warning:** the notebook's chunked Spanish-topic count has no committed
  test (verified once against the real file: 1016 of 2033). Superseded by
  task 5 parsing; move any reused counting into a tested function.
- `Path.replace` on `/Volumes` may not be atomic (object storage). It works
  (4d run succeeded); atomicity under interruption remains unverified.

Task 7 notes:

- **Delivery shape:** the branch is split into two chained PRs. PR 1 covers
  tasks 6a-6c (chunker, notebook 03, docs) through commit `62b81b6`: 526 authored
  lines. PR 2 covers tasks 7a-7b (retrieval module, notebook 04, docs) from
  `62b81b6` to `3a1913e`: 657 authored lines, based on PR 1. The two changes
  touch no shared files, so the split is clean.
- Search is a dependency-free exhaustive cosine scan in
  `src/salud_rag/retrieval/search.py`; 3,935 chunks of 384 dimensions rank in
  about 164 ms. This is deliberate: moving to a vector database is only worth
  it if the corpus grows by orders of magnitude.
- Notebook 04 assumes `sentence-transformers` runs on the cluster. Task 1 only
  recorded that embeddings returned shape `(1, 384)`, not which library served
  them; if serverless rejects the install, switch the encode call to a Unity
  Gateway embeddings endpoint and keep the prefix helpers unchanged.

Task 6 notes:
- The editable install in this virtualenv stopped resolving `salud_rag`: the
  `.pth` entry is written but this interpreter does not process `.pth` files.
  Tests resolve the package through `pythonpath = ["src"]` in
  `[tool.pytest.ini_options]`; ad-hoc scripts need `PYTHONPATH=src`.

Task 5 notes:
- Topic 5543 (Spanish) keeps a literal `</li>` in `summary_text`: the source
  XML is double-escaped and malformed there. Revisit if it hurts chunking.
- Review `review-6e7d2d39ddf819be` (5a–5b) warnings fixed before the first
  Databricks run: list-item depth no longer leaks past a closed list (no change
  on the 2026-10-02 file, where every `<li>` is closed); notebook verifies the
  XML SHA-256 against the manifest; validation runs before the table is
  overwritten; table comment escapes quotes.
- Review `review-7be8345a16320dfe` (fix commit `b3a3a75`) non-blocking findings:
  - **Warning:** the notebook's pre-write validation is not proven by a test
    (notebook lines 127–140). The 5c run exercised it once (passed); consider moving it into a tested
    function.
  - `verify_manifest_sha256` relies on the `xml_filename` and `sha256` manifest
    keys without a test for a missing key.
