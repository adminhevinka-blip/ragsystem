# API Reference

Base URL: `http://localhost:8000`

Interactive docs (try every call in the browser): <http://localhost:8000/docs>
OpenAPI schema: <http://localhost:8000/openapi.json>

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API and PostgreSQL status |
| GET | `/api/v1/documents` | List indexed PDF documents |
| POST | `/api/v1/rag/query` | Ask a question, get a grounded answer with citations |
| POST | `/api/v1/rag/query-by-vector` | Same, but you send the question's embedding (no embedding call on the server) |
| GET | `/api/v1/embedding` | Embedding provider, model, dimensions and query prefix a `query_vector` must use |
| GET | `/api/v1/sessions/{session_id}/messages` | Questions and answers of a chat session |
| DELETE | `/api/v1/sessions/{session_id}` | Delete a chat session |
| GET | `/api/v1/unanswered/groups` | Questions the documents couldn't answer, grouped by meaning |
| GET | `/api/v1/unanswered/groups/{group_id}/queries` | Every question in one group |
| DELETE | `/api/v1/unanswered/groups/{group_id}` | Remove a group (e.g. after adding a PDF that covers it) |
| GET | `/api/v1/unanswered/queries` | Every unanswered question, newest first |

**Agents.** With `AGENT_DATABASES` set (e.g. `{"bamboo": "rag_bamboo"}`), each agent has its own database. A question picks it with `"agent"` in the body. The documents, upload, sessions and unanswered endpoints take `?agent=bamboo`; without it they use the default database.

All responses are JSON. Every response includes an `X-Request-ID` header. You can send your own `X-Request-ID` (letters, digits, `.`, `_`, `-`, up to 64 characters) to correlate logs.

Start the server from the `pdf-rag-system` folder with the virtual environment active:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 1. `GET /health`

Reports whether the API is up and PostgreSQL (with pgvector and the schema) is reachable. With `AGENT_DATABASES` set, `agents` reports each agent's database the same way as `database`; `status` is `degraded` if any of them is down or not migrated, but only the default database being unreachable makes it a `503`.

**Request:** no body, no parameters.

```bash
curl -s http://localhost:8000/health
```

**Response `200`**: database reachable:

```json
{
  "status": "ok",
  "api": "ok",
  "database": {
    "status": "ok",
    "latency_ms": 1.19,
    "pgvector_version": "0.8.7",
    "schema_ready": true
  },
  "llm_provider": "ollama",
  "embedding_model": "nomic-embed-text"
}
```

**Response `503`**: database unreachable:

```json
{
  "status": "degraded",
  "api": "ok",
  "database": {
    "status": "error",
    "schema_ready": false,
    "error": "Timed out connecting to PostgreSQL"
  },
  "llm_provider": "ollama",
  "embedding_model": "nomic-embed-text"
}
```

| Field | Meaning |
|---|---|
| `status` | `ok`, or `degraded` if the database is down or `schema_ready` is false |
| `database.schema_ready` | `false` means migrations haven't run: `python -m scripts.migrate` |
| `database.pgvector_version` | installed pgvector extension version |
| `llm_provider` / `embedding_model` | what the server is configured to use |

---

## 2. `GET /api/v1/documents`

Lists the PDFs that have been ingested.

**Query parameters**

| Parameter | Type | Default | Rules |
|---|---|---|---|
| `limit` | integer | 100 | 1 to 1000 |
| `offset` | integer | 0 | 0 or more |

```bash
curl -s "http://localhost:8000/api/v1/documents"
```

```bash
curl -s "http://localhost:8000/api/v1/documents?limit=20&offset=0"
```

**Response `200`**

```json
{
  "success": true,
  "total": 1,
  "limit": 20,
  "offset": 0,
  "documents": [
    {
      "id": "ccc298ee-0c11-46b0-9019-4bf764066591",
      "filename": "BambooLoops_AI_Consolidated_Project_and_Visual_Proposal_SoLVE.pdf",
      "file_hash": "96176b74a43d5f217dbe6cfc92f9ccc93e5f7a9cb51fcefd663583659f207566",
      "file_size": 2605,
      "total_pages": 16,
      "total_chunks": 10,
      "embedding_model": "nomic-embed-text",
      "metadata": {
        "title": "BambooLoops AI",
        "empty_pages": []
      },
      "created_at": "2026-11-15T09:21:50.869703+05:30",
      "updated_at": "2026-11-15T09:21:50.869703+05:30"
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `total` | number of indexed documents (not just this page) |
| `id` | document UUID, usable in the query `filters.document_ids` |
| `filename` | path relative to `dataloads/` |
| `file_hash` | SHA-256 of the PDF; a changed file gets a new hash and is re-indexed |
| `total_chunks` | `0` means the PDF had no extractable text |
| `metadata.empty_pages` | page numbers with no extractable text |

**Errors:** `422` for an invalid `limit` or `offset`, `503` if the database is unreachable.

---

## 3. `POST /api/v1/rag/query`

Embeds the question, finds the most similar chunks in PostgreSQL, and asks the configured LLM (`LLM_PROVIDER`) for an answer based only on those chunks.

**Headers:** `Content-Type: application/json`

### Request body

| Field | Type | Required | Rules |
|---|---|---|---|
| `question` | string | **yes** | 1 to 4000 characters; surrounding whitespace is trimmed |
| `agent` | string | no | the agent asking, e.g. `bamboo` (ai-chatbot sends its app name); 1 to 64 characters: letters, digits, `_`, `-`. An agent in `AGENT_DATABASES` is answered from its own database only; no agent, or one not listed, uses the default database. |
| `session_id` | string | no | chat to continue (see [Conversations](#conversations-follow-up-questions)); 1 to 128 characters: letters, digits, `.`, `_`, `:`, `-`. Omit it to start a new chat. |
| `top_k` | integer | no | 1 to 50; default is `TOP_K` (5) |
| `similarity_threshold` | number | no | 0 to 1; minimum cosine similarity; default is `SIMILARITY_THRESHOLD` |
| `filters` | object | no | restricts which documents are searched (below) |
| `filters.filenames` | string[] | no | exact filenames, up to 100 |
| `filters.document_ids` | UUID[] | no | document IDs from `/api/v1/documents`, up to 100 |
| `filters.page_from` | integer | no | 1 or more; matches chunks that end on or after this page |
| `filters.page_to` | integer | no | 1 or more; matches chunks that start on or before this page; must be at least `page_from` |

Unknown fields are rejected with `422`. All filters given must match.

**Minimal body**

```json
{
  "question": "What does the BambooLoops AI assistant do?"
}
```

```bash
curl -s -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the BambooLoops AI assistant do?"}'
```

**With options**

```json
{
  "question": "What does the BambooLoops AI assistant do?",
  "top_k": 5,
  "similarity_threshold": 0.3
}
```

**Filter by filename and pages**

```json
{
  "question": "What does the BambooLoops AI assistant do?",
  "top_k": 3,
  "filters": {
    "filenames": ["BambooLoops_AI_Consolidated_Project_and_Visual_Proposal_SoLVE.pdf"],
    "page_from": 1,
    "page_to": 10
  }
}
```

**Filter by document ID**

```json
{
  "question": "Summarize the proposal",
  "filters": {
    "document_ids": ["ccc298ee-0c11-46b0-9019-4bf764066591"]
  }
}
```

```bash
curl -s -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the BambooLoops AI assistant do?", "top_k": 3, "filters": {"filenames": ["BambooLoops_AI_Consolidated_Project_and_Visual_Proposal_SoLVE.pdf"], "page_from": 1, "page_to": 10}}'
```

### Response `200`

The shape is the same for every provider (`claude`, `openai`, `ollama`). The `answer` text below is illustrative; it depends on your documents and model.

```json
{
  "success": true,
  "session_id": "3f2b8c1e-7a4d-4e8a-9b1f-2c6d5e4a3b21",
  "question": "What does the BambooLoops AI assistant do?",
  "retrieval_query": "What does the BambooLoops AI assistant do?",
  "answered": true,
  "answer": "The BambooLoops AI assistant is a multilingual, voice-enabled help layer that works across the whole platform rather than as a separate module [1].\n\nWhat it does:\n- Helps users discover services, communicate in Indian languages, complete listings, understand processes and access relevant knowledge [2].\n- Accepts typed or spoken Malayalam and English at launch, with more Indian languages added in phases [1].\n\nTrust controls:\n- Visible transcripts, confirmation before consequential actions, answers grounded in approved knowledge, source references, confidence checks and escalation to a human expert [1].",
  "sources": [
    {
      "id": 1,
      "document": "BambooLoops_AI_Consolidated_Project_and_Visual_Proposal_SoLVE.pdf",
      "document_id": "ccc298ee-0c11-46b0-9019-4bf764066591",
      "page": 10,
      "page_end": 16,
      "chunk_id": "c2301bcf-3b4e-4c75-847a-b02001d821e0",
      "chunk_index": 8,
      "relevance_score": 0.4248,
      "content": "BambooLoops AI | SoLVE | © 2026 SoLVE • Page 10\n\n1. The application..."
    }
  ],
  "model": "llama3.1:8b",
  "provider": "ollama",
  "usage": {
    "input_tokens": 1198,
    "output_tokens": 15
  }
}
```

| Field | Meaning |
|---|---|
| `session_id` | the chat this turn belongs to. Send it back with the next question to ask a follow-up. |
| `retrieval_query` | the question actually used for the search. Same as `question`, except for follow-ups, which are rewritten into a standalone question using the chat history. |
| `answered` | `false` when the documents didn't contain the answer. Such questions are also logged under [`/api/v1/unanswered/groups`](#5-unanswered-questions). |
| `answer` | generated from the retrieved sources only. Plain text by default (no Markdown); line breaks arrive as `\n` in the JSON. Citations like `[1]` refer to `sources[].id`. |
| `sources[].id` | citation number used in the answer: `[1]` is the source with `"id": 1` |
| `sources[].document` | PDF filename |
| `sources[].page` / `page_end` | first and last page of the chunk; equal for single-page chunks |
| `sources[].chunk_id` | chunk UUID |
| `sources[].relevance_score` | cosine similarity, 0 to 1 (higher is closer) |
| `sources[].content` | the text sent to the model |
| `model` | model ID reported by the provider |
| `provider` | `claude`, `openai` or `ollama` |
| `usage` | token counts reported by the provider |

### Answer format

Two settings in `.env` control how `answer` is written (restart the server after changing them):

| Setting | Values | Effect |
|---|---|---|
| `ANSWER_FORMAT` | `plain` (default) | Plain sentences and `- ` lists, no Markdown symbols. Safe to show to users as is. Any Markdown the model adds anyway is removed. |
| | `markdown` | Headings, bold and bullets, for apps that render Markdown. |
| | `spoken` | Natural conversational speech for a text-to-speech engine: direct answer, connected sentences, no citations, headings, lists, Markdown, emojis or symbols. `CITATION_STYLE` is ignored. See [Spoken answers](#spoken-answers-for-text-to-speech). |
| `CITATION_STYLE` | `numbered` (default) | Short `[1]`, `[2]` markers matching `sources[].id`. Numbers that don't match a source are removed. |
| | `document` | Full citations in the text, e.g. `[file.pdf, pp. 10-16]`. |

To show the answer with its sources, display `answer`, then list `sources` by `id`, for example `[1] BambooLoops_....pdf, pages 10–16`.

### Spoken answers (for text-to-speech)

With `ANSWER_FORMAT=spoken`, `answer` is written as a person would say it and can be passed straight to a TTS engine. `sources` is still returned for logging or display; it's just not mentioned in the spoken text.

```json
{
  "success": true,
  "question": "What does the BambooLoops AI assistant do?",
  "answer": "The BambooLoops AI assistant is designed to make the whole platform easier to use through voice and several languages. You can type or simply speak to it in Malayalam or English, and it will help you discover services, complete listings, understand different processes and find the information you need.\n\nThere are also safety measures built in. For example, you can see a transcript of the conversation, and the assistant asks for your confirmation before doing anything important. Its answers come from approved knowledge, and when it isn't sure, it can pass you to a human expert.",
  "sources": [ { "id": 1, "document": "BambooLoops_AI_Consolidated_Project_and_Visual_Proposal_SoLVE.pdf", "page": 10, "page_end": 16, "...": "..." } ],
  "model": "claude-sonnet-5-5",
  "provider": "claude",
  "usage": { "input_tokens": 6629, "output_tokens": 160 }
}
```

The answer text is illustrative. When nothing relevant is found, the spoken reply is `"I'm sorry, I don't have information about that right now."`

### When nothing relevant is found

If no chunk reaches the similarity threshold, the model is not called. The response is `200`:

```json
{
  "success": true,
  "session_id": "8d0c7c55-1f0e-4f0e-9a37-1c1f4b0b6a10",
  "question": "What is the capital of Peru?",
  "retrieval_query": "What is the capital of Peru?",
  "answered": false,
  "answer": "The requested information was not found in the provided documents.",
  "sources": [],
  "model": "llama3.1:8b",
  "provider": "ollama",
  "usage": {
    "input_tokens": 0,
    "output_tokens": 0
  }
}
```

If a question you expect to work returns this, lower the threshold (for example `"similarity_threshold": 0.1`) to check, then adjust `SIMILARITY_THRESHOLD` in `.env`.

### Conversations (follow-up questions)

Every response has a `session_id`. Send it with the next question and the follow-up is understood in the context of the chat:

```bash
# 1. First question: no session_id, so a new chat starts
curl -s -X POST http://localhost:8000/api/v1/rag/query -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
# → "session_id": "3f2b8c1e-...", "answer": "Customers can request a refund within 30 days of purchase [1]."

# 2. Follow-up in the same chat
curl -s -X POST http://localhost:8000/api/v1/rag/query -H "Content-Type: application/json" \
  -d '{"question": "How long does it take?", "session_id": "3f2b8c1e-..."}'
# → "retrieval_query": "How long does the refund process take?", "answer": "Refunds are processed within 5 business days [1]."
```

What happens on a follow-up:

1. The latest `CHAT_HISTORY_TURNS` turns of the session are loaded.
2. The LLM rewrites the question into a standalone one (`retrieval_query`), and that is what gets embedded and searched. On its own, "How long does it take?" matches nothing useful. Set `QUERY_REWRITE=false` to skip this extra LLM call.
3. The earlier turns are sent with the answer prompt, within `CHAT_HISTORY_MAX_TOKENS`, so the model knows what "it" means. Facts still come only from the retrieved sources.
4. The question and answer are saved to the session.

You can also send your own `session_id` (for example your app's conversation id) on the first question; the chat is created under that id. `usage` includes the tokens of the rewrite call.

---

## 3b. `POST /api/v1/rag/query-by-vector`

Same as `/rag/query`, but you embed the question yourself and send the vector. The server skips its embedding call and searches with your vector. Use it when you already have the embedding, for example from a cache or because your client embeds questions anyway.

The vector must come from the **same embedding provider, model and dimension** the documents were indexed with, and must include `EMBEDDING_QUERY_PREFIX` if one is set (e.g. `"search_query: "` for `nomic-embed-text`). Get these from `GET /api/v1/embedding`:

```json
{ "success": true, "provider": "openai", "model": "text-embedding-3-small", "dimensions": 1536, "query_prefix": "" }
```

### Request body

All `/rag/query` fields (`question`, `session_id`, `top_k`, `similarity_threshold`, `filters`), plus:

| Field | Type | Required | Rules |
|---|---|---|---|
| `query_vector` | number[] | **yes** | the question's embedding; 1 to 2000 values; no `NaN`/`Infinity`; not all zeros |
| `embedding_provider` | string | **yes** | must equal the server's `EMBEDDING_PROVIDER` (case-insensitive), e.g. `openai` |
| `embedding_model` | string | **yes** | must equal the server's `EMBEDDING_MODEL`, e.g. `text-embedding-3-small` |
| `embedding_dimensions` | integer | **yes** | must equal the length of `query_vector` and the server's `EMBEDDING_DIMENSIONS` |

`question` is still required: it goes to the LLM to write the answer and is saved in the chat. It isn't embedded.

```bash
curl -s -X POST http://localhost:8000/api/v1/rag/query-by-vector \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain the system architecture",
    "query_vector": [0.0123, -0.0456, 0.0789, "... 1536 numbers in total ..."],
    "embedding_provider": "openai",
    "embedding_model": "text-embedding-3-small",
    "embedding_dimensions": 1536,
    "top_k": 5
  }'
```

Making the vector in Python with the OpenAI SDK:

```python
from openai import OpenAI
vector = OpenAI().embeddings.create(model="text-embedding-3-small", input=query_prefix + question).data[0].embedding
```

### Response

`200` with exactly the same shape as [`/rag/query`](#response-200). `retrieval_query` always equals `question`, because your vector is used as given: follow-ups in a session still get the chat history in the answer prompt, but aren't rewritten. For good results on vague follow-ups ("how long does it take?"), embed a standalone version of the question yourself.

### How it's validated

| Check | Error |
|---|---|
| `query_vector` length ≠ `embedding_dimensions`, all zeros, `NaN`/`Infinity`, missing fields | `422 validation_error` |
| `embedding_provider` / `embedding_model` / `embedding_dimensions` differ from the server's embedding settings | `422 invalid_query_vector`, with `details.expected`, `details.received` and `details.query_prefix` |

The search then compares the vector only with chunks whose stored `embedding_model` and `embedding_provider` match (every chunk records them, see the README's *Database* section). Chunks left over from a different model are never compared with it.

```json
{
  "success": false,
  "error": {
    "code": "invalid_query_vector",
    "message": "query_vector was made with a different embedding configuration than the indexed documents",
    "details": {
      "expected": { "provider": "openai", "model": "text-embedding-3-small", "dimensions": 1536 },
      "received": { "provider": "openai", "model": "text-embedding-3-large", "dimensions": 1536 },
      "query_prefix": ""
    }
  }
}
```

---

## 4. Chat sessions

### `GET /api/v1/sessions/{session_id}/messages`

Query parameters: `limit` (1 to 1000, default 100), `offset` (default 0). Messages are oldest first.

```json
{
  "success": true,
  "session_id": "3f2b8c1e-7a4d-4e8a-9b1f-2c6d5e4a3b21",
  "total": 2,
  "limit": 100,
  "offset": 0,
  "messages": [
    {
      "id": 41,
      "question": "What is the refund policy?",
      "retrieval_query": "What is the refund policy?",
      "answer": "Customers can request a refund within 30 days of purchase [1].",
      "answered": true,
      "sources": [{ "document": "policy.pdf", "document_id": "…", "page": 3, "page_end": 3, "chunk_id": "…", "relevance_score": 0.71 }],
      "created_at": "2026-12-02T10:15:04.112Z"
    },
    {
      "id": 42,
      "question": "How long does it take?",
      "retrieval_query": "How long does the refund process take?",
      "answer": "Refunds are processed within 5 business days [1].",
      "answered": true,
      "sources": [ "…" ],
      "created_at": "2026-12-02T10:15:31.870Z"
    }
  ]
}
```

`404 session_not_found` if the session doesn't exist.

### `DELETE /api/v1/sessions/{session_id}`

Deletes the session and its messages. `204` on success, `404 session_not_found` if it doesn't exist. Questions from it that were logged as unanswered stay in the unanswered log.

---

## 5. Unanswered questions

A question is logged when the documents couldn't answer it:

| `reason` | Meaning |
|---|---|
| `no_relevant_chunks` | no chunk reached the similarity threshold, so the LLM wasn't called |
| `llm_not_found` | chunks were found, but the model said they don't contain the answer. Also covers partial answers that include the "not found" sentence. |

Similar questions are grouped by meaning, so you can see which topics are missing from your PDFs and how often they are asked. Each question's embedding (the same vector used for the search) is compared with the centre of every existing group. If the closest group is at least `UNANSWERED_GROUP_THRESHOLD` similar (cosine, default 0.8), the question joins it; otherwise it starts a new group. The group's centre is the average of its questions, and its `representative_question` is the question closest to that centre. Follow-ups are grouped by their standalone `retrieval_query`, not the vague original.

### `GET /api/v1/unanswered/groups`

Query parameters: `limit` (1 to 500, default 50), `offset`, `examples` (0 to 50, default 5). Most-asked groups first.

```json
{
  "success": true,
  "total": 2,
  "limit": 50,
  "offset": 0,
  "groups": [
    {
      "id": "0b6f4c1a-2f43-4a51-9d0e-6c7a3f1d8e22",
      "representative_question": "Do you ship to Canada?",
      "query_count": 7,
      "first_seen_at": "2026-11-28T09:02:11.481Z",
      "last_seen_at": "2026-12-02T10:20:45.006Z",
      "examples": ["Can you deliver to Toronto?", "Do you ship to Canada?", "International shipping to Canada?"]
    },
    {
      "id": "5a1e9b7d-8c2f-4e3a-b6d1-9f0c2e4a7b13",
      "representative_question": "Is there a student discount?",
      "query_count": 2,
      "first_seen_at": "2026-12-01T14:40:02.300Z",
      "last_seen_at": "2026-12-01T16:05:19.920Z",
      "examples": ["Do students get a discount?", "Is there a student discount?"]
    }
  ]
}
```

### `GET /api/v1/unanswered/groups/{group_id}/queries`

Every question in a group, newest first (`limit`, `offset`). `404 unanswered_group_not_found` for an unknown group.

```json
{
  "success": true,
  "group_id": "0b6f4c1a-2f43-4a51-9d0e-6c7a3f1d8e22",
  "total": 7,
  "limit": 100,
  "offset": 0,
  "queries": [
    {
      "id": "e3c1…",
      "group_id": "0b6f4c1a-2f43-4a51-9d0e-6c7a3f1d8e22",
      "session_id": "3f2b8c1e-7a4d-4e8a-9b1f-2c6d5e4a3b21",
      "question": "and to Toronto?",
      "retrieval_query": "Can you deliver to Toronto?",
      "reason": "no_relevant_chunks",
      "best_similarity": 0.21,
      "created_at": "2026-12-02T10:20:45.006Z"
    }
  ]
}
```

`best_similarity` is the best chunk score, even below the threshold. Values just under `SIMILARITY_THRESHOLD` suggest the threshold is too strict rather than content missing.

### `DELETE /api/v1/unanswered/groups/{group_id}`

Deletes the group and its questions, for example after uploading a PDF that answers them. `204`, or `404 unanswered_group_not_found`.

### `GET /api/v1/unanswered/queries`

All unanswered questions, newest first (`limit`, `offset`), including ones without a group (see [changing the embedding dimension](README.md#configuration)).

---

## Errors

Every error uses the same shape:

```json
{
  "success": false,
  "error": {
    "code": "validation_error",
    "message": "Request validation failed.",
    "details": [
      { "field": "top_k", "message": "Input should be less than or equal to 50", "type": "less_than_equal" }
    ]
  },
  "request_id": "cd7528cc15d942ef8ab513ca05294939"
}
```

`details` is present only when there is extra information. `request_id` matches the `X-Request-ID` response header and the server logs.

| HTTP | `error.code` | When |
|---|---|---|
| 404 | `not_found` | unknown URL |
| 404 | `session_not_found` | no chat session with that `session_id` |
| 404 | `agent_not_found` | `?agent=` names an agent that isn't in `AGENT_DATABASES` (documents, upload, sessions, unanswered) |
| 404 | `unanswered_group_not_found` | no unanswered-question group with that id |
| 405 | `method_not_allowed` | wrong HTTP method for the URL |
| 422 | `validation_error` | invalid body or parameters; `details` lists each field |
| 422 | `llm_refusal` | the model declined to answer |
| 422 | `invalid_query_vector` | `/rag/query-by-vector`: the vector's provider, model or dimensions don't match the indexed documents |
| 502 | `embedding_error` | the embedding provider (OpenAI or Ollama) failed after retries, or Ollama isn't running or the model isn't pulled |
| 502 | `llm_error` | the answer provider (Claude, OpenAI or Ollama) failed after retries, or Ollama isn't running or the model isn't pulled |
| 503 | `database_unavailable` | PostgreSQL unreachable or no free connection |
| 500 | `configuration_error`, `database_error`, `internal_error` | server-side problem; details are only in the server logs |

---

## Test cases

| Test | Request | Expected |
|---|---|---|
| Health | `GET /health` | 200, `status: ok` |
| Documents indexed | `GET /api/v1/documents` | 200, `total` above 0 |
| Normal question | `POST /api/v1/rag/query` `{"question": "What does the assistant do?"}` | 200, non-empty `sources` |
| Question not in the documents | `{"question": "What is the capital of Peru?"}` | 200, "not found" answer, `sources: []` |
| Empty question | `{"question": ""}` | 422 `validation_error` |
| Missing question | `{}` | 422 `validation_error` |
| `top_k` too large | `{"question": "hi", "top_k": 99}` | 422 `validation_error` |
| Bad threshold | `{"question": "hi", "similarity_threshold": 1.5}` | 422 `validation_error` |
| Unknown field | `{"question": "hi", "foo": 1}` | 422 `validation_error` |
| Pages reversed | `{"question": "hi", "filters": {"page_from": 5, "page_to": 2}}` | 422 `validation_error` |
| Unknown file in a filter | `{"question": "hi", "filters": {"filenames": ["nope.pdf"]}}` | 200, "not found" answer |
| Wrong method | `GET /api/v1/rag/query` | 405 `method_not_allowed` |
| Unknown URL | `GET /api/v1/nope` | 404 `not_found` |
| Ollama stopped | any valid question | 502 `embedding_error` |
