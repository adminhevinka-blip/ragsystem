"""Records exchanged with the repository layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    id: UUID
    filename: str
    file_hash: str
    file_size: int
    total_pages: int
    total_chunks: int
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class NewDocument:
    """Document fields written on insert or full replacement."""

    filename: str
    file_hash: str
    file_size: int
    total_pages: int
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding_provider: str | None = None  # written to each chunk, e.g. "openai"


@dataclass(frozen=True, slots=True)
class NewChunk:
    chunk_index: int
    content: str
    page_number: int
    page_end: int
    token_count: int
    embedding: list[float]


@dataclass(frozen=True, slots=True)
class SearchFilters:
    """Metadata filters applied to vector search."""

    filenames: tuple[str, ...] | None = None
    document_ids: tuple[UUID, ...] | None = None
    page_from: int | None = None
    page_to: int | None = None
    # Only compare with chunks embedded by this model / provider.
    embedding_model: str | None = None
    embedding_provider: str | None = None

    def is_empty(self) -> bool:
        return not (
            self.filenames
            or self.document_ids
            or self.page_from
            or self.page_to
            or self.embedding_model
            or self.embedding_provider
        )


@dataclass(frozen=True, slots=True)
class ChunkSearchResult:
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int
    page_end: int
    content: str
    token_count: int
    similarity: float  # cosine similarity, 1 - cosine distance


@dataclass(frozen=True, slots=True)
class DatabaseHealth:
    ok: bool
    latency_ms: float | None = None
    pgvector_version: str | None = None
    schema_ready: bool = False
    error: str | None = None


# --------------------------------------------------------------------------
# Conversations
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NewChatTurn:
    question: str
    retrieval_query: str  # standalone question used for vector search
    answer: str
    answered: bool
    sources: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ChatTurn:
    id: int
    session_id: str
    question: str
    retrieval_query: str
    answer: str
    answered: bool
    sources: list[dict[str, Any]]
    created_at: datetime


# --------------------------------------------------------------------------
# Unanswered questions
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NewUnansweredQuery:
    question: str
    retrieval_query: str
    reason: str  # "no_relevant_chunks" | "llm_not_found"
    embedding: list[float]
    session_id: str | None = None
    best_similarity: float | None = None


@dataclass(frozen=True, slots=True)
class UnansweredQuery:
    id: UUID
    group_id: UUID | None
    session_id: str | None
    question: str
    retrieval_query: str
    reason: str
    best_similarity: float | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class UnansweredGroup:
    id: UUID
    representative_question: str
    query_count: int
    first_seen_at: datetime
    last_seen_at: datetime
    examples: list[str] = field(default_factory=list)  # distinct recent questions

