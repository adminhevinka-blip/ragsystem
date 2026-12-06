"""HTTP routes.

Handlers are plain ``def`` functions: the database driver and SDK clients are
synchronous, so FastAPI runs each request in its worker thread pool.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, File, Path, Query, Response, UploadFile, status
from fastapi.responses import JSONResponse

from app.api.dependencies import (
    get_chat_reader,
    get_document_reader,
    get_document_uploader,
    get_root_container,
    get_unanswered_reader,
)
from app.api.schemas import (
    SESSION_ID_PATTERN,
    QueryFilters,
    ChatMessage,
    ChatSource,
    DatabaseStatus,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
    EmbeddingConfigResponse,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SessionHistoryResponse,
    SourceReference,
    UnansweredGroupInfo,
    UnansweredGroupListResponse,
    UnansweredQueryInfo,
    UnansweredQueryListResponse,
    Usage,
    VectorQueryRequest,
)
from app.container import ChatReader, DocumentReader, DocumentUploader, ServiceContainer, UnansweredReader
from app.core.exceptions import SessionNotFoundError, UnansweredGroupNotFoundError
from app.embeddings.embedding_service import EmbeddingSpec
from app.services.rag_service import RAGAnswer
from app.vectorstore.models import DatabaseHealth, DocumentRecord, SearchFilters, UnansweredQuery

health_router = APIRouter(tags=["health"])
api_router = APIRouter(prefix="/api/v1")

_ERRORS = {
    422: {"model": ErrorResponse, "description": "Validation error or model refusal"},
    502: {"model": ErrorResponse, "description": "Embedding or LLM provider error"},
    503: {"model": ErrorResponse, "description": "Database unavailable"},
}


@health_router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "Database unreachable"}},
)
def health(container: ServiceContainer = Depends(get_root_container)) -> JSONResponse:
    """The default database, and each agent's. 503 only when the default one is unreachable."""
    db = container.database.check_health()
    agents = {name: _database_status(kb.database.check_health()) for name, kb in sorted(container.agents.items())}
    ready = db.ok and db.schema_ready and all(a.status == "ok" and a.schema_ready for a in agents.values())
    body = HealthResponse(
        status="ok" if ready else "degraded",
        database=_database_status(db),
        agents=agents or None,
        llm_provider=container.settings.llm_provider,
        embedding_model=container.settings.embedding_model,
    )
    return JSONResponse(
        status_code=status.HTTP_200_OK if db.ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=body.model_dump(mode="json", exclude_none=True),
    )


def _database_status(db: DatabaseHealth) -> DatabaseStatus:
    return DatabaseStatus(
        status="ok" if db.ok else "error",
        latency_ms=db.latency_ms,
        pgvector_version=db.pgvector_version,
        schema_ready=db.schema_ready,
        error=db.error,
    )


@api_router.get("/documents", response_model=DocumentListResponse, tags=["documents"], responses={503: _ERRORS[503]})
def list_documents(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    reader: DocumentReader = Depends(get_document_reader),
) -> DocumentListResponse:
    documents = reader.list_documents(limit=limit, offset=offset)
    return DocumentListResponse(
        total=reader.count_documents(),
        limit=limit,
        offset=offset,
        documents=[_document_info(d) for d in documents],
    )


_UPLOAD_MESSAGES = {
    "created": "Document indexed.",
    "updated": "Existing document re-embedded with the uploaded file.",
    "already_exists": "This file is already indexed (same SHA-256); nothing was embedded.",
}


@api_router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
    responses={
        200: {"model": DocumentUploadResponse, "description": "Already indexed, or an existing document was updated"},
        409: {"model": ErrorResponse, "description": "Another document has this filename, or an ingestion run is in progress"},
        413: {"model": ErrorResponse, "description": "PDF exceeds MAX_PDF_SIZE_MB"},
        **_ERRORS,
    },
)
def upload_document(
    file: UploadFile = File(description="The PDF to index."),
    replace: bool = Query(default=False, description="Overwrite a different document that has the same filename."),
    uploader: DocumentUploader = Depends(get_document_uploader),
) -> JSONResponse:
    try:
        result = uploader.ingest_upload(file.file, file.filename, replace=replace)
    finally:
        file.file.close()
    body = DocumentUploadResponse(
        status=result.status,
        message=_UPLOAD_MESSAGES[result.status],
        document=_document_info(result.document),
        chunks_written=result.chunks_written,
        embedding_tokens=result.embedding_tokens,
    )
    return JSONResponse(
        status_code=status.HTTP_201_CREATED if result.status == "created" else status.HTTP_200_OK,
        content=body.model_dump(mode="json"),
    )


def _document_info(d: DocumentRecord) -> DocumentInfo:
    return DocumentInfo(
        id=d.id,
        filename=d.filename,
        file_hash=d.file_hash,
        file_size=d.file_size,
        total_pages=d.total_pages,
        total_chunks=d.total_chunks,
        embedding_model=d.embedding_model,
        metadata=d.metadata,
        created_at=d.created_at,
        updated_at=d.updated_at,
    )


@api_router.post("/rag/query", response_model=QueryResponse, tags=["rag"], responses=_ERRORS)
def query(request: QueryRequest, container: ServiceContainer = Depends(get_root_container)) -> QueryResponse:
    """Answer a question from the knowledge base of the agent it names (the default one otherwise)."""
    service = container.rag_service_for(request.agent)
    result = service.answer(
        request.question,
        session_id=request.session_id,
        top_k=request.top_k,
        similarity_threshold=request.similarity_threshold,
        filters=_search_filters(request.filters),
    )
    return _query_response(result)


@api_router.post(
    "/rag/query-by-vector",
    response_model=QueryResponse,
    tags=["rag"],
    responses={
        **_ERRORS,
        422: {
            "model": ErrorResponse,
            "description": "Validation error, model refusal, or a query_vector whose provider, model or "
            "dimensions don't match the indexed documents (invalid_query_vector)",
        },
    },
)
def query_by_vector(
    request: VectorQueryRequest, container: ServiceContainer = Depends(get_root_container)
) -> QueryResponse:
    """Same as /rag/query, but the caller supplies the question's embedding, so no embedding call is made."""
    service = container.rag_service_for(request.agent)
    result = service.answer_with_vector(
        request.question,
        request.query_vector,
        EmbeddingSpec(
            provider=request.embedding_provider,
            model=request.embedding_model,
            dimensions=request.embedding_dimensions,
        ),
        session_id=request.session_id,
        top_k=request.top_k,
        similarity_threshold=request.similarity_threshold,
        filters=_search_filters(request.filters),
    )
    return _query_response(result)


@api_router.get("/embedding", response_model=EmbeddingConfigResponse, tags=["rag"])
def embedding_config(container: ServiceContainer = Depends(get_root_container)) -> EmbeddingConfigResponse:
    """The embedding settings a query_vector must be made with."""
    settings = container.settings
    return EmbeddingConfigResponse(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        query_prefix=settings.embedding_query_prefix,
    )


def _search_filters(f: QueryFilters | None) -> SearchFilters | None:
    if not f:
        return None
    return SearchFilters(
        filenames=tuple(f.filenames) if f.filenames else None,
        document_ids=tuple(f.document_ids) if f.document_ids else None,
        page_from=f.page_from,
        page_to=f.page_to,
    )


def _query_response(result: RAGAnswer) -> QueryResponse:
    return QueryResponse(
        session_id=result.session_id,
        question=result.question,
        retrieval_query=result.retrieval_query,
        answered=result.answered,
        answer=result.answer,
        sources=[
            SourceReference(
                id=number,
                document=s.filename,
                document_id=s.document_id,
                page=s.page_number,
                page_end=s.page_end,
                chunk_id=s.chunk_id,
                chunk_index=s.chunk_index,
                relevance_score=round(s.similarity, 4),
                content=s.content,
            )
            # Same order and numbering as the <source id="N"> tags the model cited.
            for number, s in enumerate(result.sources, start=1)
        ],
        model=result.model,
        provider=result.provider,
        usage=Usage(input_tokens=result.input_tokens, output_tokens=result.output_tokens),
    )


# --------------------------------------------------------------------------
# Chat sessions
# --------------------------------------------------------------------------

_SessionId = Path(min_length=1, max_length=128, pattern=SESSION_ID_PATTERN)
_NOT_FOUND = {404: {"model": ErrorResponse, "description": "Not found"}}


@api_router.get(
    "/sessions/{session_id}/messages",
    response_model=SessionHistoryResponse,
    tags=["sessions"],
    responses={**_NOT_FOUND, 503: _ERRORS[503]},
)
def session_messages(
    session_id: str = _SessionId,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    chats: ChatReader = Depends(get_chat_reader),
) -> SessionHistoryResponse:
    turns = chats.list_turns(session_id, limit=limit, offset=offset)
    if turns is None:
        raise SessionNotFoundError(f"Session {session_id!r} not found")
    return SessionHistoryResponse(
        session_id=session_id,
        total=chats.count_turns(session_id),
        limit=limit,
        offset=offset,
        messages=[
            ChatMessage(
                id=t.id,
                question=t.question,
                retrieval_query=t.retrieval_query,
                answer=t.answer,
                answered=t.answered,
                sources=[ChatSource.model_validate(src) for src in t.sources],
                created_at=t.created_at,
            )
            for t in turns
        ],
    )


@api_router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["sessions"],
    responses={**_NOT_FOUND, 503: _ERRORS[503]},
)
def delete_session(session_id: str = _SessionId, chats: ChatReader = Depends(get_chat_reader)) -> Response:
    if not chats.delete_session(session_id):
        raise SessionNotFoundError(f"Session {session_id!r} not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------
# Unanswered questions
# --------------------------------------------------------------------------


@api_router.get(
    "/unanswered/groups",
    response_model=UnansweredGroupListResponse,
    tags=["unanswered"],
    responses={503: _ERRORS[503]},
)
def unanswered_groups(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    examples: int = Query(default=5, ge=0, le=50, description="Example questions per group."),
    reader: UnansweredReader = Depends(get_unanswered_reader),
) -> UnansweredGroupListResponse:
    groups = reader.list_groups(limit=limit, offset=offset, examples=examples)
    return UnansweredGroupListResponse(
        total=reader.count_groups(),
        limit=limit,
        offset=offset,
        groups=[
            UnansweredGroupInfo(
                id=g.id,
                representative_question=g.representative_question,
                query_count=g.query_count,
                first_seen_at=g.first_seen_at,
                last_seen_at=g.last_seen_at,
                examples=list(g.examples),
            )
            for g in groups
        ],
    )


@api_router.get(
    "/unanswered/groups/{group_id}/queries",
    response_model=UnansweredQueryListResponse,
    tags=["unanswered"],
    responses={**_NOT_FOUND, 503: _ERRORS[503]},
)
def unanswered_group_queries(
    group_id: UUID,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    reader: UnansweredReader = Depends(get_unanswered_reader),
) -> UnansweredQueryListResponse:
    if not reader.group_exists(group_id):
        raise UnansweredGroupNotFoundError(f"Unanswered-question group {group_id} not found")
    queries = reader.list_queries(group_id=group_id, limit=limit, offset=offset)
    return UnansweredQueryListResponse(
        group_id=group_id,
        total=reader.count_queries(group_id=group_id),
        limit=limit,
        offset=offset,
        queries=[_unanswered_info(q) for q in queries],
    )


@api_router.delete(
    "/unanswered/groups/{group_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["unanswered"],
    responses={**_NOT_FOUND, 503: _ERRORS[503]},
)
def delete_unanswered_group(group_id: UUID, reader: UnansweredReader = Depends(get_unanswered_reader)) -> Response:
    """Remove a group and its questions, e.g. after uploading a PDF that covers the topic."""
    if not reader.delete_group(group_id):
        raise UnansweredGroupNotFoundError(f"Unanswered-question group {group_id} not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@api_router.get(
    "/unanswered/queries",
    response_model=UnansweredQueryListResponse,
    tags=["unanswered"],
    responses={503: _ERRORS[503]},
)
def unanswered_queries(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    reader: UnansweredReader = Depends(get_unanswered_reader),
) -> UnansweredQueryListResponse:
    queries = reader.list_queries(limit=limit, offset=offset)
    return UnansweredQueryListResponse(
        total=reader.count_queries(), limit=limit, offset=offset, queries=[_unanswered_info(q) for q in queries]
    )


def _unanswered_info(q: UnansweredQuery) -> UnansweredQueryInfo:
    return UnansweredQueryInfo(
        id=q.id,
        group_id=q.group_id,
        session_id=q.session_id,
        question=q.question,
        retrieval_query=q.retrieval_query,
        reason=q.reason,  # type: ignore[arg-type]  # constrained by a CHECK in the database
        best_similarity=q.best_similarity,
        created_at=q.created_at,
    )
