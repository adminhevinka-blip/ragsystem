"""Request and response schemas for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import AGENT_NAME_PATTERN

# --------------------------------------------------------------------------
# Query
# --------------------------------------------------------------------------


class QueryFilters(BaseModel):
    """Metadata filters; all supplied conditions must match."""

    model_config = ConfigDict(extra="forbid")

    filenames: list[str] | None = Field(
        default=None, max_length=100, description="Restrict to these document filenames."
    )
    document_ids: list[UUID] | None = Field(default=None, max_length=100)
    page_from: int | None = Field(default=None, ge=1, description="Chunks ending on or after this page.")
    page_to: int | None = Field(default=None, ge=1, description="Chunks starting on or before this page.")

    @field_validator("filenames")
    @classmethod
    def _clean_filenames(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [v.strip() for v in value if v and v.strip()]
        return cleaned or None

    @model_validator(mode="after")
    def _check_pages(self) -> "QueryFilters":
        if self.page_from and self.page_to and self.page_from > self.page_to:
            raise ValueError("page_from must be less than or equal to page_to")
        return self


SESSION_ID_PATTERN = r"^[A-Za-z0-9._:-]+$"


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {"question": "Explain the system architecture", "top_k": 5},
                {"question": "How does it scale?", "session_id": "3f2b8c1e-7a4d-4e8a-9b1f-2c6d5e4a3b21"},
            ]
        },
    )

    question: str = Field(min_length=1, max_length=4000, description="Natural-language question.")
    agent: str | None = Field(
        default=None,
        pattern=AGENT_NAME_PATTERN,
        description="The agent asking, e.g. bamboo: its knowledge base answers (see AGENT_DATABASES). "
        "Omit it, or name an agent without one, for the default knowledge base.",
    )
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=SESSION_ID_PATTERN,
        description="Chat session to continue. Earlier questions in the session are used to understand "
        "follow-ups. Omit it to start a new session; the response returns the id to send next time.",
    )
    top_k: int | None = Field(default=None, ge=1, le=50, description="Number of chunks to retrieve (default TOP_K).")
    similarity_threshold: float | None = Field(
        default=None, ge=0, le=1, description="Minimum cosine similarity (default SIMILARITY_THRESHOLD)."
    )
    filters: QueryFilters | None = None


class VectorQueryRequest(QueryRequest):
    """A question plus its embedding, computed by the caller."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,  # NaN / Infinity in query_vector -> 422
        json_schema_extra={
            "examples": [
                {
                    "question": "Explain the system architecture",
                    "query_vector": [0.0123, -0.0456, 0.0789],
                    "embedding_provider": "openai",
                    "embedding_model": "text-embedding-3-small",
                    "embedding_dimensions": 3,
                    "top_k": 5,
                }
            ]
        },
    )

    question: str = Field(
        min_length=1,
        max_length=4000,
        description="The question query_vector was made from. Sent to the LLM and saved in the chat; not embedded.",
    )
    query_vector: list[float] = Field(
        min_length=1,
        max_length=2000,
        description="Embedding of the question, made with the same provider, model and dimensions as the "
        "indexed documents (see GET /api/v1/embedding), with EMBEDDING_QUERY_PREFIX prepended if one is set.",
    )
    embedding_provider: str = Field(min_length=1, max_length=64, description="e.g. openai or ollama.")
    embedding_model: str = Field(min_length=1, max_length=200, description="e.g. text-embedding-3-small.")
    embedding_dimensions: int = Field(ge=1, le=2000, description="Must equal the length of query_vector.")

    @model_validator(mode="after")
    def _check_vector(self) -> "VectorQueryRequest":
        if len(self.query_vector) != self.embedding_dimensions:
            raise ValueError(
                f"query_vector has {len(self.query_vector)} values but embedding_dimensions is "
                f"{self.embedding_dimensions}"
            )
        if not any(self.query_vector):
            raise ValueError("query_vector is all zeros")
        return self


class EmbeddingConfigResponse(BaseModel):
    """How to embed a question for POST /api/v1/rag/query-by-vector."""

    success: Literal[True] = True
    provider: str
    model: str
    dimensions: int
    query_prefix: str = Field(description="Prepend this to the question before embedding it (often empty).")


class SourceReference(BaseModel):
    id: int = Field(description="Citation number used in the answer, e.g. [1]")
    document: str
    document_id: UUID
    page: int
    page_end: int
    chunk_id: UUID
    chunk_index: int
    relevance_score: float
    content: str


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class QueryResponse(BaseModel):
    success: Literal[True] = True
    session_id: str = Field(description="Send this back as session_id to ask a follow-up question.")
    question: str
    retrieval_query: str = Field(
        description="The standalone question used for the search. Differs from question when a follow-up "
        "was rewritten using the conversation history."
    )
    answered: bool = Field(description="False when the documents did not contain the answer.")
    answer: str
    sources: list[SourceReference]
    model: str
    provider: str
    usage: Usage


# --------------------------------------------------------------------------
# Chat sessions
# --------------------------------------------------------------------------


class ChatSource(BaseModel):
    document: str
    document_id: UUID
    page: int
    page_end: int
    chunk_id: UUID
    relevance_score: float


class ChatMessage(BaseModel):
    id: int
    question: str
    retrieval_query: str
    answer: str
    answered: bool
    sources: list[ChatSource]
    created_at: datetime


class SessionHistoryResponse(BaseModel):
    success: Literal[True] = True
    session_id: str
    total: int
    limit: int
    offset: int
    messages: list[ChatMessage] = Field(description="Oldest first.")


# --------------------------------------------------------------------------
# Unanswered questions
# --------------------------------------------------------------------------


class UnansweredGroupInfo(BaseModel):
    id: UUID
    representative_question: str = Field(description="The question closest to the centre of the group.")
    query_count: int = Field(description="How many times a question in this group was asked.")
    first_seen_at: datetime
    last_seen_at: datetime
    examples: list[str] = Field(description="Distinct questions in the group, most recent first.")


class UnansweredGroupListResponse(BaseModel):
    success: Literal[True] = True
    total: int
    limit: int
    offset: int
    groups: list[UnansweredGroupInfo] = Field(description="Most-asked first.")


class UnansweredQueryInfo(BaseModel):
    id: UUID
    group_id: UUID | None
    session_id: str | None
    question: str
    retrieval_query: str
    reason: Literal["no_relevant_chunks", "llm_not_found"] = Field(
        description="no_relevant_chunks: no chunk passed the similarity threshold, so the LLM was not "
        "called. llm_not_found: chunks were found but the model said they don't contain the answer."
    )
    best_similarity: float | None = Field(description="Best chunk similarity, even if below the threshold.")
    created_at: datetime


class UnansweredQueryListResponse(BaseModel):
    success: Literal[True] = True
    group_id: UUID | None = None
    total: int
    limit: int
    offset: int
    queries: list[UnansweredQueryInfo] = Field(description="Newest first.")


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------


class DocumentInfo(BaseModel):
    id: UUID
    filename: str
    file_hash: str
    file_size: int
    total_pages: int
    total_chunks: int
    embedding_model: str
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    success: Literal[True] = True
    status: Literal["created", "updated", "already_exists"] = Field(
        description="created: new document indexed. updated: an existing document was re-embedded. "
        "already_exists: the same file (by SHA-256) is already indexed, nothing was embedded."
    )
    message: str
    document: DocumentInfo
    chunks_written: int
    embedding_tokens: int


class DocumentListResponse(BaseModel):
    success: Literal[True] = True
    total: int
    limit: int
    offset: int
    documents: list[DocumentInfo]


# --------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------


class DatabaseStatus(BaseModel):
    status: Literal["ok", "error"]
    latency_ms: float | None = None
    pgvector_version: str | None = None
    schema_ready: bool = False
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api: Literal["ok"] = "ok"
    database: DatabaseStatus
    # Each agent's own database (AGENT_DATABASES); left out when there are none.
    agents: dict[str, DatabaseStatus] | None = None
    llm_provider: str
    embedding_model: str


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    error: ErrorBody
    request_id: str | None = None
