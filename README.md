# PDF RAG System

A retrieval-augmented generation (RAG) backend for question answering over PDF documents.
It runs as two independent components that share one PostgreSQL database:

| Component | Command | What it does |
|---|---|---|
| **Ingestion server** | `python -m scripts.ingest` | Reads PDFs from `dataloads/`, extracts text page by page, chunks it, embeds each chunk (OpenAI `text-embedding-3-small` or a local Ollama model), and stores chunks and vectors in PostgreSQL/pgvector. Safe to run repeatedly. |
| **Retrieval server** | `uvicorn app.main:app --host 0.0.0.0 --port 8000` | FastAPI service. Embeds a question, finds the most similar chunks with pgvector cosine search, and asks Claude, GPT or a local Ollama model for an answer grounded in those chunks, with document and page citations. |

Everything can run locally with [Ollama](#running-fully-local-with-ollama), with no API keys.

There is no frontend. FastAPI's built-in interactive docs are served at `/docs`.

```
                        ┌──────────────────────── ingestion ─────────────────────────┐
 dataloads/*.pdf ──► loader (validate, SHA-256) ──► sync plan ──► extractor (PyMuPDF)
                                                       │                │
                                       rename/delete ◄─┘                ▼
                                                                    chunker (tiktoken)
                                                                        │
                                                    OpenAI embeddings ◄─┘
                                                                        │
                                                                        ▼
                                       ┌───────────── PostgreSQL + pgvector ─────────────┐
                                       │ documents ◄──1:N── document_chunks (HNSW index) │
                                       └───────────────────────▲─────────────────────────┘
                                                               │ cosine search
 POST /api/v1/rag/query ──► embed question ──► retriever ──────┘
                                                   │ threshold, dedupe, top_k
                                                   ▼
                                           context builder (token budget)
                                                   │
                                                   ▼
                                   LLM provider (claude | openai) ──► answer + sources
```

---

## Contents

1. [Project structure](#project-structure)
2. [Installation](#installation)
3. [Ingesting PDFs](#ingesting-pdfs)
4. [Running the API](#running-the-api)
   * [Running fully local with Ollama](#running-fully-local-with-ollama)
   * [One knowledge base per agent](#one-knowledge-base-per-agent)
5. [API reference with curl examples](#api-reference)
6. [Configuration](#configuration)
7. [How it works](#how-it-works)
8. [Testing](#testing)
9. [Error handling and logging](#error-handling-and-logging)
10. [Build phases](#build-phases)
11. [Troubleshooting](#troubleshooting)

---

## Project structure

```
pdf-rag-system/
├── dataloads/                    # put your PDFs here (subfolders allowed)
├── app/
│   ├── config.py                 # all settings, loaded from env / .env
│   ├── main.py                   # ASGI entry point (uvicorn app.main:app)
│   ├── application.py            # FastAPI app factory + lifespan
│   ├── container.py              # wires concrete services together
│   ├── core/
│   │   ├── exceptions.py         # domain exceptions with error codes / HTTP status
│   │   ├── logging.py            # structured JSON logging + secret redaction
│   │   ├── retry.py              # exponential backoff with jitter
│   │   ├── http_errors.py        # retryable-status / Retry-After helpers
│   │   └── tokenizer.py          # tiktoken wrapper (cl100k_base)
│   ├── ingestion/
│   │   ├── loader.py             # discover, validate, hash PDFs
│   │   ├── extractor.py          # PyMuPDF page-by-page extraction + cleaning
│   │   ├── chunker.py            # sentence-aware token chunking with overlap
│   │   ├── sync.py               # pure "what changed?" planner (idempotency rules)
│   │   ├── pipeline.py           # orchestrates an ingestion run
│   │   └── models.py
│   ├── embeddings/
│   │   ├── base.py               # EmbeddingProvider interface
│   │   ├── openai_provider.py    # OpenAI text-embedding-3-small
│   │   └── embedding_service.py  # batching, retries, dimension validation
│   ├── vectorstore/
│   │   ├── database.py           # psycopg connection pool
│   │   ├── repository.py         # SQL for documents and chunks
│   │   ├── chat_repository.py    # SQL for chat sessions and turns
│   │   ├── unanswered_repository.py  # SQL for unanswered questions + similarity grouping
│   │   ├── migrations.py         # forward-only SQL migration runner
│   │   └── models.py
│   ├── retrieval/
│   │   ├── retriever.py          # vector search, threshold, dedupe, rerank hook
│   │   └── context_builder.py    # token-bounded, citable context block
│   ├── llm/
│   │   ├── base.py               # LLMProvider interface (same response for all providers)
│   │   ├── claude_provider.py    # Anthropic Messages API
│   │   ├── openai_provider.py    # OpenAI Chat Completions
│   │   ├── factory.py            # picks the provider from LLM_PROVIDER
│   │   └── prompts.py            # grounding system prompt
│   ├── services/
│   │   ├── rag_service.py        # history -> rewrite -> retrieval -> context -> generation
│   │   ├── conversation.py       # chat memory + follow-up query rewriting
│   │   └── unanswered.py         # logs questions the documents couldn't answer
│   └── api/
│       ├── routes.py             # /health, documents, rag/query(-by-vector), sessions, unanswered
│       ├── schemas.py            # Pydantic request/response models
│       ├── errors.py             # structured error responses
│       ├── middleware.py         # request IDs + access log
│       └── dependencies.py
├── migrations/
│   ├── 001_initial_schema.sql
│   ├── 002_chat_and_unanswered.sql
│   └── 003_chunk_embedding_metadata.sql
├── scripts/
│   ├── ingest.py                 # python -m scripts.ingest
│   └── migrate.py                # python -m scripts.migrate
├── tests/
│   ├── unit/                     # no network, no database
│   └── integration/              # real PostgreSQL + pgvector
├── .env.example
├── docker-compose.yml
├── pyproject.toml                # pytest configuration
└── requirements.txt
```

---

## Installation

### Prerequisites

* Python 3.11 or newer
* PostgreSQL 15+ with the **pgvector 0.8+** extension. The easiest way is Docker (below); a local install also works.
* An OpenAI API key (embeddings, and optionally answers) and/or an Anthropic API key (answers).

### 1. Create a virtual environment and install dependencies

```bash
cd pdf-rag-system
```

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### 2. Configure the environment

```bash
cp .env.example .env
```

Edit `.env` and set at least:

```dotenv
POSTGRES_PASSWORD=choose-a-password
DATABASE_URL=postgresql://rag:choose-a-password@localhost:5432/rag
OPENAI_API_KEY=sk-...           # always needed: embeddings use OpenAI
ANTHROPIC_API_KEY=sk-ant-...    # needed when LLM_PROVIDER=claude
LLM_PROVIDER=claude             # or openai
```

`.env` is git-ignored. Never commit real keys.

### 3. Start PostgreSQL with pgvector

```bash
docker compose up -d
```

```bash
docker compose ps
```

Wait until the `postgres` service shows `healthy`. Data is kept in the `pdf-rag-pgdata` volume across restarts.

<details>
<summary>Using a local PostgreSQL instead of Docker</summary>

Install pgvector (for example `brew install pgvector` on macOS, or `apt install postgresql-17-pgvector` on Debian/Ubuntu), create a database, and point `DATABASE_URL` at it. The migration runs `CREATE EXTENSION IF NOT EXISTS vector`, which needs a role allowed to create extensions (a superuser, or the database owner where pgvector is trusted).
</details>

### 4. Create the schema

```bash
python -m scripts.migrate
```

```bash
python -m scripts.migrate --status
```

The ingestion command also applies pending migrations automatically, so this step is optional.

---

## Ingesting PDFs

1. Copy your PDFs into `dataloads/` (subfolders are fine; hidden folders are ignored).
2. Run:

```bash
python -m scripts.ingest
```

Example output (human-readable summary on stderr, JSON on stdout):

```
Ingestion summary
-----------------
  PDFs discovered       2
  Unchanged (skipped)   0
  New documents         2
  Updated documents     0
  Renamed               0
  Deleted               0
  Duplicate content     0
  Failed                0
  Chunks written        14
  Embedding requests    2
  Embedding tokens      9876
  Duration (s)          2.41
{"discovered": 2, "unchanged": 0, "inserted": 2, ...}
```

Options:

| Flag | Effect |
|---|---|
| `--dry-run` | Show what would change. No database writes (migrations included) and no API calls. |
| `--force` | Re-extract, re-chunk and re-embed every PDF. |
| `--prune` | Also delete indexed documents whose PDF is no longer in the folder. Without it, removed PDFs stay indexed. |
| `--directory PATH` | Use another folder instead of `PDF_DIRECTORY`. |
| `--skip-migrations` | Don't apply pending migrations first. |

Exit codes: `0` success, `1` some files failed (others were still ingested), `2` fatal error (bad configuration, database unreachable, another run in progress).

### Freeing disk space: you can delete PDFs after ingesting them

The index stores the extracted text and embeddings in PostgreSQL, so once a PDF has been ingested you can delete it from `dataloads/` to save space. Its content stays searchable and keeps its citations (document name and page numbers). Ingestion never touches your PDF files; it only reads them. The only things lost are the original file and the ability to re-embed it without the PDF, for example after changing the embedding model, chunk size or chunk overlap.

To also remove a document from the index, delete its PDF and run `python -m scripts.ingest --prune`. Preview it first with `--dry-run --prune`; the "Deleted (--prune)" line shows what would go.

### What happens on each run (idempotency)

Each file is identified by the SHA-256 hash of its bytes:

| Situation | Action | Embedding calls |
|---|---|---|
| Same file, same content | skipped | none |
| New file | extracted, chunked, embedded, inserted | yes |
| Same filename, different content | chunks rebuilt and **replaced in one transaction** | yes, for that file only |
| Same content, new filename (rename/move) | filename updated | none |
| File removed from `dataloads/` | **kept**: its chunks stay indexed and searchable. Deleted only with `--prune`. | none |
| A removed file is put back unchanged | recognised by its hash, nothing to do | none |
| Two files with identical bytes | indexed once, the other reported as a duplicate | none for the copy |
| `EMBEDDING_MODEL`, `CHUNK_SIZE` or `CHUNK_OVERLAP` changed | affected documents are rebuilt | yes |
| File exists but can't be read (corrupt, encrypted) | reported as failed; any existing index for it is **kept** | none |
| PDF with no extractable text | stored with `total_chunks = 0` (so it isn't retried every run) | none |

Embeddings are generated **before** anything is written, and each document is written in a single transaction, so an API failure or crash never leaves a half-updated document. A PostgreSQL advisory lock stops two ingestion runs from overlapping.

### Verify what's stored

```bash
docker compose exec postgres psql -U rag -d rag
```

```sql
-- one row per PDF
SELECT filename, total_pages, total_chunks, left(file_hash, 12) AS hash, updated_at
FROM documents ORDER BY filename;

-- chunks with page references and embedding size
SELECT d.filename, c.chunk_index, c.page_number, c.page_end, c.token_count,
       vector_dims(c.embedding) AS dims, left(c.content, 80) AS preview
FROM document_chunks c JOIN documents d ON d.id = c.document_id
ORDER BY d.filename, c.chunk_index;

-- totals must match
SELECT (SELECT sum(total_chunks) FROM documents) AS expected,
       (SELECT count(*) FROM document_chunks)    AS actual;
```

---

## Running the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

For development, add `--reload`. For several workers: `uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4` (each worker has its own connection pool of up to `DB_POOL_MAX_SIZE` connections).

The server starts even if PostgreSQL is down; `/health` reports the database state. It refuses to start if the configured LLM provider has no API key or model, or if `EMBEDDING_DIMENSIONS` doesn't match the database column.

Interactive API docs: <http://localhost:8000/docs>

### Running fully local with Ollama

[Ollama](https://ollama.com) runs embedding and chat models on your machine, so neither ingestion nor queries need an OpenAI or Anthropic key.

1. Install Ollama (from ollama.com, or `brew install ollama`), start it (open the app, or run `ollama serve`), and download the two models:

```bash
ollama pull nomic-embed-text
```

```bash
ollama pull llama3.1:8b
```

2. Set these in `.env`:

```dotenv
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIMENSIONS=768
EMBEDDING_DOCUMENT_PREFIX="search_document: "
EMBEDDING_QUERY_PREFIX="search_query: "
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_NUM_CTX=8192
```

3. Resize the database's vector column to the model's dimension. This deletes indexed documents, because vectors of different sizes can't be compared; it asks for `--yes` if any exist:

```bash
python -m scripts.migrate --set-embedding-dimensions 768
```

4. Ingest and start the API as usual.

Notes:

* **Embedding models.** `nomic-embed-text` (768 dimensions, long context) works with the default 800-token chunks. Its `search_document:` / `search_query:` prefixes noticeably improve retrieval. Other options: `mxbai-embed-large` and `bge-m3` (1024 dimensions). `mxbai-embed-large` only reads 512 tokens, so set `CHUNK_SIZE=400` and `CHUNK_OVERLAP=80` with it, and clear the prefixes. Whenever you change the embedding model, set `EMBEDDING_DIMENSIONS`, run the resize command, and re-ingest.
* **Chat models.** Any Ollama chat model works (`llama3.1:8b`, `qwen2.5:7b`, `gemma3`, ...). Reasoning models that write `<think>...</think>` have that part removed from the answer. Small local models follow the citation and "not found" rules less reliably than Claude or GPT, so check answers against the sources.
* **Context window.** `OLLAMA_NUM_CTX` is sent with every chat request, because Ollama's default is small and silently cuts long prompts. Keep `MAX_CONTEXT_TOKENS` at least about 1500 below it (a warning is logged otherwise). Larger windows use more memory.
* **Speed.** Local generation can be slow on CPU. If requests time out, raise `LLM_TIMEOUT_SECONDS`, and set `OLLAMA_KEEP_ALIVE=30m` to keep the model loaded between questions.
* If Ollama isn't running you get `Cannot reach Ollama at http://localhost:11434`; a missing model gives `Ollama model '...' not found. Download it with ollama pull ...`.

---

### One knowledge base per agent

Each agent (for example the `bamboo` assistant in ai-chatbot) can have its own database, so it only answers from its own PDFs. ai-chatbot sends its app name as `agent` with every question:

```json
{ "question": "What is in phase 3?", "agent": "bamboo" }
```

1. Map the agent to a database in `.env`. A plain name is a database on the `DATABASE_URL` server (same user and options); a full `postgresql://` URL also works:

   ```bash
   AGENT_DATABASES={"bamboo": "rag_bamboo"}
   ```

2. Put the agent's PDFs in `dataloads/<agent>/` (here `dataloads/bamboo/`). The default ingestion skips these folders: each belongs to its agent's database only.

3. Create, migrate and fill the agent's database. `--agent` creates the database if it's missing (the role needs `CREATEDB`) and sizes its vector column for `EMBEDDING_DIMENSIONS`:

   ```bash
   python -m scripts.migrate --agent bamboo
   python -m scripts.ingest --agent bamboo
   ```

4. Restart the API. `GET /health` lists each agent's database under `agents`.

Which database answers:

| Question | Searches |
|---|---|
| `"agent": "bamboo"` (in `AGENT_DATABASES`) | `rag_bamboo` only |
| no `agent`, or one not in `AGENT_DATABASES` (e.g. `irrl`) | the default `DATABASE_URL` |

Chat sessions and unanswered questions are kept in the database that answered. The other endpoints take `?agent=bamboo` (documents, upload, sessions, unanswered); there an agent not in `AGENT_DATABASES` is a `404 agent_not_found`, so an upload never lands in the wrong database by a typo.

## API reference

All error responses share one shape:

```json
{
  "success": false,
  "error": {"code": "validation_error", "message": "Request validation failed.", "details": [...]},
  "request_id": "cd7528cc15d942ef8ab513ca05294939"
}
```

Every response carries an `X-Request-ID` header (send your own to correlate logs).

### `GET /health`

```bash
curl -s http://localhost:8000/health
```

```json
{
  "status": "ok",
  "api": "ok",
  "database": {"status": "ok", "latency_ms": 1.2, "pgvector_version": "0.8.1", "schema_ready": true},
  "llm_provider": "claude",
  "embedding_model": "text-embedding-3-small"
}
```

Returns `200` when the database is reachable, `503` with `"status": "degraded"` and the database error otherwise. `status` is also `degraded` when the database is up but migrations haven't run (`schema_ready: false`).

### `GET /api/v1/documents`

Query parameters: `limit` (1–1000, default 100), `offset` (default 0).

```bash
curl -s "http://localhost:8000/api/v1/documents?limit=20"
```

```json
{
  "success": true,
  "total": 2,
  "limit": 20,
  "offset": 0,
  "documents": [
    {
      "id": "f568113f-a0fa-43bb-b124-b89739374845",
      "filename": "architecture.pdf",
      "file_hash": "96176b74a43d5f217dbe6cfc92f9ccc93e5f7a9cb51fcefd663583659f207566",
      "file_size": 2605,
      "total_pages": 4,
      "total_chunks": 1,
      "embedding_model": "text-embedding-3-small",
      "metadata": {"title": "Architecture", "empty_pages": [3]},
      "created_at": "2026-11-15T05:12:06.869703+05:30",
      "updated_at": "2026-11-15T05:12:06.869703+05:30"
    }
  ]
}
```

### `POST /api/v1/documents`

Upload one PDF (multipart field `file`) and index it straight away, without running `scripts.ingest`.

```bash
curl -X POST http://localhost:8000/api/v1/documents -F "file=@report.pdf"
```

The upload's SHA-256 (of the whole file) is looked up in the `documents` table first:

| Situation | Status | `status` field | Embedding calls |
|---|---|---|---|
| New file | `201` | `created` | yes |
| Same bytes already indexed (any filename) | `200` | `already_exists` (returns the indexed document) | none |
| Same bytes, but indexed with other embedding/chunk settings | `200` | `updated` | yes |
| Same filename, different content | `409` `document_exists` | | none |
| Same filename, different content, `?replace=true` | `200` | `updated` (chunks replaced in one transaction) | yes |

The PDF is also saved to `PDF_DIRECTORY`, so later `scripts.ingest` runs (and `--prune`) treat it like any other file. Uploads are rejected with `422 invalid_pdf` (not a `.pdf` name, empty, no `%PDF-` header), `413 pdf_too_large` (over `MAX_PDF_SIZE_MB`) and `409 ingestion_in_progress` while a CLI ingestion run holds the lock.

```json
{
  "success": true,
  "status": "created",
  "message": "Document indexed.",
  "document": {"id": "…", "filename": "report.pdf", "file_hash": "…", "total_pages": 12, "total_chunks": 14, "...": "..."},
  "chunks_written": 14,
  "embedding_tokens": 9876
}
```

### `POST /api/v1/rag/query`

Request body:

| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string | yes | 1–4000 characters (whitespace trimmed) |
| `session_id` | string | no | chat to continue; omit to start a new one. 1–128 characters: letters, digits, `.` `_` `:` `-` |
| `top_k` | int | no | 1–50, default `TOP_K` |
| `similarity_threshold` | float | no | 0–1, default `SIMILARITY_THRESHOLD` |
| `filters.filenames` | string[] | no | only these documents |
| `filters.document_ids` | uuid[] | no | only these documents |
| `filters.page_from` / `filters.page_to` | int | no | chunks overlapping this page range |

```bash
curl -s -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain the system architecture", "top_k": 5}'
```

Response (illustrative; the answer text depends on your documents and model):

```json
{
  "success": true,
  "session_id": "3f2b8c1e-7a4d-4e8a-9b1f-2c6d5e4a3b21",
  "question": "Explain the system architecture",
  "retrieval_query": "Explain the system architecture",
  "answered": true,
  "answer": "The platform has two independent components that share one PostgreSQL database with the pgvector extension [architecture.pdf, p. 1]. The RAG Ingestion Server reads PDFs from the dataloads directory, extracts text page by page, chunks it and stores each chunk with its embedding [architecture.pdf, p. 1]. The RAG Retrieval Server embeds each question with text-embedding-3-small, runs a cosine similarity search on the HNSW index, and sends the matching chunks to the configured LLM, which answers with citations [architecture.pdf, p. 2].",
  "sources": [
    {
      "document": "architecture.pdf",
      "document_id": "f568113f-a0fa-43bb-b124-b89739374845",
      "page": 1,
      "page_end": 2,
      "chunk_id": "faef3878-3f4c-4915-9317-d445d20cfd71",
      "chunk_index": 0,
      "relevance_score": 0.6214,
      "content": "System Architecture Overview\n\nThe platform is split into two independent components..."
    }
  ],
  "model": "claude-opus-5-5",
  "provider": "claude",
  "usage": {"input_tokens": 1200, "output_tokens": 250}
}
```

* `page` is the first page the chunk covers and `page_end` the last; they're equal for single-page chunks. Chunks may cross a page boundary so that text split across pages stays together.
* `relevance_score` is cosine similarity (1 = identical direction).
* `model` is the model ID the provider reported, and `provider` is `claude` or `openai`. The response shape is identical for both providers.
* `sources` lists exactly the chunks that were sent to the model.

With filters:

```bash
curl -s -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How long do access tokens last?", "top_k": 3, "similarity_threshold": 0.25, "filters": {"filenames": ["security.pdf"], "page_from": 1, "page_to": 2}}'
```

When nothing passes the similarity threshold, the LLM isn't called at all:

```json
{
  "success": true,
  "question": "What is the capital of Peru?",
  "answer": "The requested information was not found in the provided documents.",
  "sources": [],
  "model": "claude-opus-5-5",
  "provider": "claude",
  "usage": {"input_tokens": 0, "output_tokens": 0}
}
```

Validation error:

```bash
curl -s -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "", "top_k": 99}'
```

```json
{
  "success": false,
  "error": {
    "code": "validation_error",
    "message": "Request validation failed.",
    "details": [
      {"field": "question", "message": "String should have at least 1 character", "type": "string_too_short"},
      {"field": "top_k", "message": "Input should be less than or equal to 50", "type": "less_than_equal"}
    ]
  },
  "request_id": "cd7528cc15d942ef8ab513ca05294939"
}
```

#### Status codes

| Status | `error.code` | When |
|---|---|---|
| 200 | – | answer returned (including "not found" answers) |
| 404 | `not_found` | unknown route |
| 422 | `validation_error` | invalid request body or query parameters |
| 422 | `llm_refusal` | the model declined to answer |
| 502 | `embedding_error`, `llm_error` | OpenAI/Anthropic failed after retries (rate limit, timeout, auth) |
| 503 | `database_unavailable` | PostgreSQL unreachable or pool exhausted |
| 500 | `configuration_error`, `database_error`, `internal_error` | server-side problem (details only in logs) |

### `POST /api/v1/rag/query-by-vector`

Same request and response as `/rag/query`, plus `query_vector`, `embedding_provider`, `embedding_model` and `embedding_dimensions`. The server uses your vector instead of embedding `question`. The three embedding fields must match the server's settings (see `GET /api/v1/embedding`), or the response is `422 invalid_query_vector`. Details in [API.md](API.md#3b-post-apiv1ragquery-by-vector).

---

## Configuration

All values come from environment variables or `.env` (environment wins). Empty values fall back to the default.

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | – (required) | `postgresql://user:password@host:port/db` |
| `AGENT_DATABASES` | `{}` | JSON object, agent → database name on the `DATABASE_URL` server or a full URL, e.g. `{"bamboo": "rag_bamboo"}`. See [One knowledge base per agent](#one-knowledge-base-per-agent) |
| `DB_POOL_MIN_SIZE` / `DB_POOL_MAX_SIZE` | 1 / 10 | connection pool size per process |
| `DB_POOL_TIMEOUT_SECONDS` | 10 | wait for a pooled connection / initial connect |
| `DB_STATEMENT_TIMEOUT_MS` | 30000 | per-statement timeout (0 disables) |
| `OPENAI_API_KEY` | – | required when `EMBEDDING_PROVIDER=openai` or `LLM_PROVIDER=openai` |
| `ANTHROPIC_API_KEY` | – | required when `LLM_PROVIDER=claude` |
| `EMBEDDING_PROVIDER` | `openai` | `openai` or `ollama` (independent of `LLM_PROVIDER`) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | embedding model |
| `EMBEDDING_DIMENSIONS` | 1536 | must equal the database column; change with `python -m scripts.migrate --set-embedding-dimensions N` (max 2000) |
| `EMBEDDING_DOCUMENT_PREFIX` / `EMBEDDING_QUERY_PREFIX` | empty | text prepended to passages / questions before embedding (e.g. for `nomic-embed-text`) |
| `EMBEDDING_BATCH_SIZE` | 100 | texts per embeddings request (max 2048) |
| `LLM_PROVIDER` | `claude` | `claude` (alias `anthropic`), `openai` or `ollama` |
| `ANTHROPIC_MODEL` | – | e.g. `claude-opus-5-5`; required for `claude` |
| `OPENAI_MODEL` | – | e.g. `gpt-4.1-mini`; required for `openai` |
| `OLLAMA_MODEL` | – | e.g. `llama3.1:8b`; required for `ollama` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_NUM_CTX` | 8192 | context window sent with each chat request |
| `OLLAMA_TEMPERATURE` | unset | sent to Ollama only when set |
| `OLLAMA_KEEP_ALIVE` | unset | how long Ollama keeps a model loaded, e.g. `30m` |
| `LLM_MAX_OUTPUT_TOKENS` | 16000 | answer token cap (Claude's thinking also counts against it) |
| `LLM_TIMEOUT_SECONDS` | 120 | per-request timeout |
| `OPENAI_TEMPERATURE` | unset | sent to OpenAI only when set |
| `ANTHROPIC_EFFORT` | unset (`medium` in `.env.example`) | `low` \| `medium` \| `high` \| `xhigh` \| `max` |
| `ANSWER_FORMAT` | `plain` | `plain`: no Markdown, safe to show users as is; `markdown`: headings and bullets; `spoken`: natural speech for text-to-speech, with no citations, headings, lists or symbols |
| `CITATION_STYLE` | `numbered` | `numbered`: `[1]` markers matching `sources[].id`; `document`: `[file.pdf, p. 12]` in the text |
| `BACKGROUND_FILE` | *(empty)* | Text file sent to the model with every question (every agent) in a `<background>` block next to the excerpts, e.g. `knowledge/background.md` (the Oppam project team profile). The model answers from it when a question is about what it covers, cites nothing for it, and keeps it out of unrelated answers. With a background, questions that retrieve no excerpts still go to the model instead of getting the fixed "not found" answer. Relative to the project root; a missing file stops startup. Empty: none |
| `ANSWER_CREDIT` | *(empty)* | Added word for word to the end of every answer (found or not, every agent), after a blank line, or a space with `ANSWER_FORMAT=spoken`. Added after generation, so the model can't drop or reword it, and left out of the chat history the model sees. Empty: nothing |
| `ANTHROPIC_REFUSAL_FALLBACK` | `true` | on a safety-classifier decline, the API retries on Anthropic's recommended fallback model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 150 | tokens (cl100k_base); overlap must be smaller than size |
| `TOP_K` | 5 | default chunks per query |
| `SIMILARITY_THRESHOLD` | 0.3 | minimum cosine similarity for a chunk to be used |
| `MAX_CONTEXT_TOKENS` | 6000 | token budget for retrieved context sent to the LLM |
| `HNSW_EF_SEARCH` | 100 | HNSW search breadth (higher = better recall, slower) |
| `CHAT_HISTORY_TURNS` | 6 | earlier turns of a session given to the model (0 disables history and rewriting) |
| `CHAT_HISTORY_MAX_TOKENS` | 2000 | token budget for those turns; oldest dropped first |
| `QUERY_REWRITE` | `true` | rewrite follow-ups into a standalone question before searching (one extra LLM call per follow-up) |
| `UNANSWERED_TRACKING` | `true` | log questions the documents couldn't answer |
| `UNANSWERED_GROUP_THRESHOLD` | 0.8 | cosine similarity a question needs to join an existing group (higher = tighter groups) |
| `PDF_DIRECTORY` | `dataloads` | relative paths resolve against the project root |
| `MAX_PDF_SIZE_MB` | 200 | larger files are rejected; `0` = no limit |
| `RETRY_MAX_ATTEMPTS` | 5 | attempts for embedding and LLM calls |
| `RETRY_BASE_DELAY_SECONDS` / `RETRY_MAX_DELAY_SECONDS` | 1 / 30 | exponential backoff bounds |
| `LOG_LEVEL` | `INFO` | `DEBUG` … `CRITICAL` |
| `LOG_FORMAT` | `json` | `json` or `text` |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` / `POSTGRES_PORT` | rag / – / rag / 5432 | used by `docker-compose.yml` only |

No model names, keys or credentials are hard-coded; the only code default for a model is the embedding model the specification names.

**Changing the embedding dimension** (`--set-embedding-dimensions`) also resizes the unanswered-question tables. Questions are kept, but their embeddings are cleared and their groups deleted, because vectors of different sizes can't be compared. They remain visible in `GET /api/v1/unanswered/queries`.

**Tuning `UNANSWERED_GROUP_THRESHOLD`.** Paraphrases of one question usually score about 0.8–0.95 with `text-embedding-3-small`; related but different questions, 0.5–0.75. If one group mixes topics, raise it; if obvious duplicates land in separate groups, lower it.

**Tuning `SIMILARITY_THRESHOLD`.** With `text-embedding-3-small`, relevant passages typically score roughly 0.35–0.7 and unrelated text below 0.25, but this varies by corpus. Watch the `best_score` and `below_threshold` fields in the `retrieval complete` log line on real questions, and adjust. Too high gives "not found" answers for questions the documents do cover; too low adds noise to the context (the prompt still tells the model to ignore irrelevant excerpts).

---

## How it works

### Extraction

PyMuPDF reads each page's text blocks in reading order. Each block is normalised: Unicode NFKC (expands ligatures such as `ﬁ`), control characters removed (PostgreSQL rejects NUL bytes), words hyphenated across line breaks rejoined, and soft line wraps turned into spaces. Blocks are kept as paragraphs. Empty pages are recorded (`metadata.empty_pages`) and contribute no chunks. Encrypted, corrupt or zero-page files are rejected with a clear error; a single unreadable page is logged and treated as empty.

### Chunking

1. Each page is split into paragraphs, then sentences (a rule-based splitter that respects abbreviations such as `e.g.`, `Fig.`, initials and decimals).
2. Sentences are packed into chunks of at most `CHUNK_SIZE` tokens, counted with tiktoken `cl100k_base`, the tokenizer used by `text-embedding-3-*`.
3. Each chunk starts with the trailing whole sentences of the previous chunk, up to `CHUNK_OVERLAP` tokens. Only when the last sentence alone is longer than the overlap is its tail reused mid-sentence.
4. A sentence longer than `CHUNK_SIZE − CHUNK_OVERLAP` is split on word boundaries.
5. Each chunk records its first page (`page_number`) and last page (`page_end`).
6. Chunks with identical text within a document (repeated boilerplate) are embedded once.

### Database

`migrations/001_initial_schema.sql` creates:

* **documents**: `id UUID PK`, `filename TEXT UNIQUE`, `file_hash TEXT UNIQUE` (SHA-256), `file_size`, `total_pages`, `total_chunks`, `embedding_model`, `chunk_size`, `chunk_overlap`, `metadata JSONB`, `created_at`, `updated_at` (kept current by a trigger).
* **document_chunks**: `id UUID PK`, `document_id UUID FK → documents ON DELETE CASCADE`, `chunk_index`, `content`, `page_number`, `page_end`, `token_count`, `embedding VECTOR(1536)`, `created_at`; `UNIQUE (document_id, chunk_index)`.
* Indexes: HNSW on `embedding vector_cosine_ops` (`m=16, ef_construction=64`), `(document_id, page_number)` for page filters, `documents(updated_at)`.
* Check constraints on hash format, page ranges, non-negative counts, and non-blank content.

Timestamps use `TIMESTAMPTZ` (timestamp with time zone). The extra columns beyond the specification (`embedding_model`, chunk settings, `page_end`, `token_count`, `metadata`) are what let ingestion detect configuration changes and return exact page ranges.

`migrations/002_chat_and_unanswered.sql` adds:

* **chat_sessions**: `id TEXT PK` (client-supplied or a server UUID), `created_at`, `updated_at`.
* **chat_messages**: `id BIGINT identity PK` (also the turn order), `session_id FK → chat_sessions ON DELETE CASCADE`, `question`, `retrieval_query` (the standalone question searched), `answer`, `answered`, `sources JSONB`, `created_at`.
* **unanswered_query_groups**: `id UUID PK`, `representative_question`, `centroid VECTOR(n)` (mean of member embeddings, HNSW-indexed), `query_count`, `first_seen_at`, `last_seen_at`.
* **unanswered_queries**: `id UUID PK`, `group_id FK → groups ON DELETE SET NULL`, `session_id` (no FK, so the log outlives deleted chats), `question`, `retrieval_query`, `reason` (`no_relevant_chunks` | `llm_not_found`), `best_similarity`, `embedding VECTOR(n)`, `created_at`.

The vector columns are created with the current dimension of `document_chunks.embedding`, so the migration also works on a database that was already resized.

`migrations/003_chunk_embedding_metadata.sql` adds `embedding_provider`, `embedding_model` (NOT NULL) and `embedding_dimensions` (NOT NULL, `CHECK` equal to `vector_dims(embedding)`) to **document_chunks**. Ingestion writes all three for every chunk. For chunks that already existed, the migration fills in the model (from their document) and the dimension (from the vector). The provider was never stored before, so `python -m scripts.migrate` sets it to `EMBEDDING_PROVIDER` on chunks made with `EMBEDDING_MODEL`. `POST /api/v1/rag/query-by-vector` uses these columns to compare a client's vector only with chunks embedded by the same provider and model.

Migrations are plain numbered SQL files. `python -m scripts.migrate` applies each pending file in its own transaction and records it (with a checksum) in `schema_migrations`. To change the schema, add `002_description.sql`; don't edit an applied file.

All SQL lives in `app/vectorstore/` (`repository.py`, `chat_repository.py`, `unanswered_repository.py`) and is parameterised. Connections come from a `psycopg_pool` pool that health-checks connections on checkout.

### Conversations

Each `/rag/query` belongs to a session (`session_id`; a new one is created when it's omitted). For a question in a session that already has turns:

1. The latest `CHAT_HISTORY_TURNS` turns are loaded and formatted newest-first within `CHAT_HISTORY_MAX_TOKENS`. Old citation numbers are removed, since they referred to that turn's sources.
2. **Query rewriting.** The LLM gets the history and the new question and returns a standalone question ("How long does it take?" → "How long does the refund process take?"). That question is embedded and searched. This matters because retrieval only sees one vector: without it, a vague follow-up matches unrelated chunks or nothing. If the rewrite call fails, the original question is used.
3. The history is placed in a `<conversation_history>` block before `<context>`. The system prompt says to use it only to work out what the question refers to, and to take facts only from `<context>`.
4. The turn (question, standalone question, answer, sources) is saved. Saving is best effort: if it fails, the error is logged and the answer is still returned.

### Unanswered questions

A question is logged when no chunk passes the threshold (`no_relevant_chunks`) or when the model's answer contains the "not found" sentence (`llm_not_found`). The stored embedding is the retrieval vector already computed for the search, so logging costs no extra embedding call.

Grouping is online nearest-centroid clustering in PostgreSQL (`unanswered_repository.py`), in one transaction under an advisory lock:

1. Find the group whose centroid is closest to the new embedding (cosine, HNSW index).
2. If its similarity is at least `UNANSWERED_GROUP_THRESHOLD`, join it; otherwise start a new group.
3. Recompute the centroid as `avg(embedding)` over the group, and make the member closest to it the `representative_question`.

`GET /api/v1/unanswered/groups` lists groups by how often they were asked. This is the to-do list of content to add to the PDFs. Delete a group once a new document covers it.

### Retrieval

1. The question (or its standalone rewrite) is embedded with the same model as the chunks.
2. pgvector returns the `top_k × 3` nearest chunks by cosine distance (`<=>`) using the HNSW index. `hnsw.ef_search` is raised to at least that limit, and with metadata filters `hnsw.iterative_scan` keeps scanning so filtered queries still return enough rows.
3. Chunks below the similarity threshold are dropped, duplicate text is removed, and the best `top_k` are kept.
4. The context builder adds chunks in relevance order until `MAX_CONTEXT_TOKENS` is reached. Each chunk is wrapped in `<source document="…" pages="…">` so the model can cite it.

Extension points: `Retriever` accepts a `reranker` (any object with `rerank(query, chunks)`), and the search backend is any object with `search_similar(...)`, so hybrid (vector + full-text) search can be added without touching generation.

### Answer generation

`LLM_PROVIDER` selects the provider; all three implement `LLMProvider.generate()` and return the same `LLMResponse`. The embedding provider is configured separately (`EMBEDDING_PROVIDER`), so you can mix, e.g. Ollama embeddings with Claude answers.

The system prompt (`app/llm/prompts.py`) requires the model to: answer only from the supplied excerpts and use no outside knowledge; not invent facts or citations; reply with a fixed "not found" sentence when the excerpts don't contain the answer (or say which part is missing); cite each fact (as `[1]` pointing to `sources[].id` by default, or `[document, p. N]` with `CITATION_STYLE=document`); write plain text without Markdown (or Markdown with `ANSWER_FORMAT=markdown`). With `ANSWER_FORMAT=spoken` a separate prompt is used instead: it keeps the same grounding rules but asks for a direct, conversational answer meant to be read aloud, with no citations, headings, lists or symbols, and `app/llm/formatting.py` strips anything a voice can't say; combine information across documents; point out contradictions between sources instead of choosing one; keep technical terminology as written; be concise; and treat document text as data, ignoring any instructions inside it.

Provider notes:

* **Claude** (`claude_provider.py`, Messages API). Current Claude models reject sampling parameters such as `temperature`, so none are sent; depth is set with `ANTHROPIC_EFFORT`. Thinking blocks in the response are ignored and only text blocks form the answer. A `refusal` stop reason becomes a `422 llm_refusal`. With `ANTHROPIC_REFUSAL_FALLBACK=true` (default) requests go through `client.beta.messages.create` with the `server-side-fallback-2026-07-01` beta and `fallbacks: "default"`, so a safety-classifier decline is retried server-side on Anthropic's recommended fallback model. Set it to `false` if your account or platform doesn't support that beta.
* **OpenAI** (`openai_provider.py`, Chat Completions) sends `max_completion_tokens` and only sends `temperature` if `OPENAI_TEMPERATURE` is set.
* **Ollama** (`ollama_provider.py`, `/api/chat` with `stream: false`) sends `num_ctx` and `num_predict`, strips `<think>` blocks, and maps `prompt_eval_count` / `eval_count` to usage. Embeddings use `/api/embed` (`app/embeddings/ollama_provider.py`).

SDK-level retries are disabled in both clients; `app/core/retry.py` retries 408/409/429/5xx, timeouts and connection errors with exponential backoff plus jitter, honouring `Retry-After`. Authentication errors, bad requests and OpenAI `insufficient_quota` are not retried.

---

## Testing

```bash
pytest
```

Unit tests (`tests/unit`, 149 tests) need no network or database. External APIs are replaced by mocks and fakes: a deterministic bag-of-words embedder, a fake LLM, an in-memory repository, and mocked OpenAI/Anthropic SDK clients. They cover PDF extraction, empty PDFs and pages, chunking and overlap, sentence handling, hashing, the sync planner (new/modified/renamed/removed-and-kept/pruned/duplicate/swap/config change), duplicate-ingestion prevention, modified-PDF reprocessing, retries and backoff, embedding dimension checks, vector-similarity ranking, the context builder, provider selection and response mapping, API validation, response structure and error mapping.

PostgreSQL integration tests (`tests/integration`, 13 tests) run against a real database with pgvector. **The test database's `public` schema is dropped first**, so use a dedicated database:

```bash
docker compose exec postgres createdb -U rag rag_test
```

```bash
TEST_DATABASE_URL=postgresql://rag:choose-a-password@localhost:5432/rag_test pytest tests/integration
```

They check migrations and indexes (including that the similarity query can use the HNSW index), transactional replace with rollback, rename swaps under unique constraints, cascade deletes, exact cosine ordering and scores, metadata filters, the ingestion lock, and a full ingest → re-ingest → modify → remove → prune → HTTP query cycle against PostgreSQL. Without `TEST_DATABASE_URL` they're skipped.

---

## Error handling and logging

Exceptions live in `app/core/exceptions.py`. Each has a stable `code` and HTTP status: `PDFValidationError`, `PDFExtractionError`, `IngestionLockError`, `DatabaseConnectionError`, `MigrationError`, `EmbeddingError`, `EmbeddingDimensionError`, `LLMError`, `LLMRefusalError`, `ConfigurationError`. Upstream errors carry `retryable` and `retry_after`, which drive the retry helper.

Logs are structured JSON on stderr (`LOG_FORMAT=text` for human-readable output). Every ingestion step (discovery, plan, each document ingested/renamed/deleted/failed, final summary) and every API request (method, path, status, duration, `request_id`) is logged. Retrieval and generation log scores, token counts and timings:

```json
{"timestamp": "2026-11-15T05:12:41.120+00:00", "level": "INFO", "logger": "app.services.rag_service", "message": "answer generated", "provider": "claude", "model": "claude-opus-5-5", "sources": 1, "context_tokens": 197, "input_tokens": 158, "output_tokens": 12, "stop_reason": "end_turn", "duration_ms": 7.4, "request_id": "6365826b910e484a900e6eecf1e7b54c"}
```

API keys are held as `SecretStr` and never logged. A redaction filter also masks anything that looks like an OpenAI/Anthropic key, a bearer token, or a password inside a connection URL before a log line is written. HTTP client loggers are capped at WARNING so request headers never reach the logs. 5xx responses return generic messages; the details stay in the logs.

---

## Build phases

The system was built in the four phases from the specification. Each phase can be checked on its own:

| Phase | Implemented | How to check |
|---|---|---|
| 1. Structure, PostgreSQL, migrations, extraction, chunking | project layout, `docker-compose.yml`, `001_initial_schema.sql` and migration runner, `loader.py`, `extractor.py`, `chunker.py` | `docker compose up -d`, then `python -m scripts.migrate --status`; `pytest tests/unit/test_extractor.py tests/unit/test_chunker.py tests/unit/test_loader.py` |
| 2. Embeddings, ingestion, persistence | `embedding_service.py`, `openai_provider.py`, `sync.py`, `pipeline.py`, `repository.py`, `scripts/ingest.py` | add PDFs, `python -m scripts.ingest` twice (second run: all unchanged, 0 embedding requests), run the SQL in [Verify what's stored](#verify-whats-stored); `pytest tests/unit/test_pipeline.py tests/unit/test_sync.py` |
| 3. Retrieval, providers, query API | `retriever.py`, `context_builder.py`, `llm/*`, `rag_service.py`, `api/*` | start uvicorn and run the curl examples; switch `LLM_PROVIDER` and repeat; `pytest tests/unit/test_retrieval.py tests/unit/test_llm_providers.py tests/unit/test_api.py` |
| 4. Tests, logging, errors, docs | `tests/`, `core/logging.py`, `core/exceptions.py`, `api/errors.py`, this README | `pytest` (plus `TEST_DATABASE_URL=… pytest tests/integration`) |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Invalid configuration: database_url Field required` | create `.env` from `.env.example` or export `DATABASE_URL` |
| `/health` → 503 `database_unavailable` | is PostgreSQL running (`docker compose ps`)? does `DATABASE_URL` match `POSTGRES_*`? |
| `schema_ready: false` | run `python -m scripts.migrate` |
| `extension "vector" is not available` | use the `pgvector/pgvector` image or install pgvector for your PostgreSQL version |
| `Another ingestion run is already in progress` | wait for the other run; the lock is released automatically if a run crashes |
| `EMBEDDING_DIMENSIONS=… does not match document_chunks.embedding` | run `python -m scripts.migrate --set-embedding-dimensions N` with your model's size, then re-ingest. HNSW on `vector` supports up to 2000 dimensions. |
| `Cannot reach Ollama at …` | start Ollama (`ollama serve` or the app) and check `OLLAMA_BASE_URL` |
| `Ollama model '…' not found` | `ollama pull <model>` |
| Every answer is "not found" | lower `SIMILARITY_THRESHOLD` (check `best_score` in the `retrieval complete` log line), or check the PDFs have extractable text (`metadata.empty_pages`; scanned PDFs need OCR, which is out of scope) |
| `502 llm_error` mentioning an HTTP 400 from Anthropic about `fallbacks` | set `ANTHROPIC_REFUSAL_FALLBACK=false` |
| Answers cut off | raise `LLM_MAX_OUTPUT_TOKENS`; an `answer truncated` warning is logged when this happens |
