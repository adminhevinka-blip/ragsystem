"""Wire concrete services together (composition root for the API)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import BinaryIO, Protocol
from uuid import UUID

from app.config import Settings
from app.core.exceptions import AgentNotFoundError, ConfigurationError, DatabaseError
from app.core.logging import get_logger
from app.core.tokenizer import TiktokenTokenizer
from app.embeddings.embedding_service import EmbeddingService, create_embedding_service
from app.ingestion.chunker import TextChunker
from app.ingestion.pipeline import IngestionPipeline, UploadResult
from app.llm.base import LLMProvider
from app.llm.factory import create_llm_provider
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.retriever import Retriever
from app.services.conversation import ConversationMemory, QueryRewriter
from app.services.rag_service import RAGService
from app.services.unanswered import UnansweredTracker
from app.vectorstore.chat_repository import ChatRepository
from app.vectorstore.database import Database
from app.vectorstore.models import ChatTurn, DatabaseHealth, DocumentRecord, UnansweredGroup, UnansweredQuery
from app.vectorstore.repository import DocumentRepository
from app.vectorstore.unanswered_repository import UnansweredRepository

logger = get_logger(__name__)


class HealthCheck(Protocol):
    def check_health(self) -> DatabaseHealth: ...
    def close(self) -> None: ...


class DocumentReader(Protocol):
    def list_documents(self, *, limit: int = 100, offset: int = 0) -> list[DocumentRecord]: ...
    def count_documents(self) -> int: ...


class DocumentUploader(Protocol):
    def ingest_upload(self, source: BinaryIO, filename: str | None, *, replace: bool = False) -> UploadResult: ...


class ChatReader(Protocol):
    def list_turns(self, session_id: str, *, limit: int = 100, offset: int = 0) -> list[ChatTurn] | None: ...
    def count_turns(self, session_id: str) -> int: ...
    def delete_session(self, session_id: str) -> bool: ...


class UnansweredReader(Protocol):
    def list_groups(self, *, limit: int = 50, offset: int = 0, examples: int = 5) -> list[UnansweredGroup]: ...
    def count_groups(self) -> int: ...
    def group_exists(self, group_id: UUID) -> bool: ...
    def delete_group(self, group_id: UUID) -> bool: ...
    def list_queries(self, *, group_id: UUID | None = None, limit: int = 100, offset: int = 0) -> list[UnansweredQuery]: ...
    def count_queries(self, *, group_id: UUID | None = None) -> int: ...


@dataclass
class ServiceContainer:
    """A knowledge base: one database with its documents, chats and unanswered questions.

    The container the API starts with is the default knowledge base (DATABASE_URL);
    ``agents`` holds one more per agent in AGENT_DATABASES.
    """

    settings: Settings
    database: HealthCheck
    documents: DocumentReader
    rag_service: RAGService
    uploader: DocumentUploader | None = None
    chats: ChatReader | None = None
    unanswered: UnansweredReader | None = None
    agents: dict[str, "ServiceContainer"] = field(default_factory=dict)

    def for_agent(self, agent: str | None) -> "ServiceContainer":
        """The agent's own knowledge base, or this one when no agent is given."""
        if not agent:
            return self
        try:
            return self.agents[agent]
        except KeyError:
            known = ", ".join(sorted(self.agents)) or "none"
            raise AgentNotFoundError(
                f"Agent {agent!r} has no knowledge base of its own (agents with one: {known})"
            ) from None

    def rag_service_for(self, agent: str | None) -> RAGService:
        """Answers questions for an agent: from its own knowledge base, else from the default one."""
        if agent and agent in self.agents:
            return self.agents[agent].rag_service
        if agent:
            logger.info("agent has no knowledge base of its own; using the default", extra={"agent": agent})
        return self.rag_service

    def close(self) -> None:
        for agent in self.agents.values():
            agent.close()
        self.database.close()


def build_container(settings: Settings) -> ServiceContainer:
    """The default knowledge base, plus one per agent in AGENT_DATABASES.

    The knowledge bases share the tokenizer, the embedding service and the LLM client;
    each has its own database pool.
    """
    tokenizer = TiktokenTokenizer(settings.tokenizer_encoding)
    embedding_service = create_embedding_service(settings)
    llm = create_llm_provider(settings)
    container = _build_knowledge_base(
        settings,
        tokenizer,
        embedding_service,
        llm,
        application_name="pdf-rag-api",
        skip_dirs=settings.agents,
    )
    try:
        for agent in settings.agents:
            container.agents[agent] = _build_knowledge_base(
                settings.for_agent(agent),
                tokenizer,
                embedding_service,
                llm,
                application_name=f"pdf-rag-api-{agent}",
            )
            logger.info("agent knowledge base configured", extra={"agent": agent})
    except Exception:
        container.close()
        raise
    return container


def _build_knowledge_base(
    settings: Settings,
    tokenizer: TiktokenTokenizer,
    embedding_service: EmbeddingService,
    llm: LLMProvider,
    *,
    application_name: str,
    skip_dirs: list[str] | None = None,
) -> ServiceContainer:
    database = Database(settings, application_name=application_name)
    # Don't block startup on the database: /health reports its status.
    database.open(wait=False)
    try:
        repository = DocumentRepository(database)
        _check_embedding_dimension(repository, settings)

        uploader = IngestionPipeline(
            repository=repository,
            embedding_service=embedding_service,
            chunker=TextChunker(tokenizer, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap),
            pdf_directory=settings.pdf_directory_path,
            embedding_model=settings.embedding_model,
            max_pdf_size_bytes=settings.max_pdf_size_bytes,
            skip_dirs=skip_dirs or (),
        )
        retriever = Retriever(
            embedding_service=embedding_service,
            searcher=repository,
            default_top_k=settings.top_k,
            similarity_threshold=settings.similarity_threshold,
            candidate_multiplier=settings.retrieval_candidate_multiplier,
            ef_search=settings.hnsw_ef_search,
        )
        chats = ChatRepository(database)
        unanswered = UnansweredRepository(database)
        rag_service = RAGService(
            retriever=retriever,
            context_builder=ContextBuilder(tokenizer, max_tokens=settings.max_context_tokens),
            llm=llm,
            answer_format=settings.answer_format,
            citation_style=settings.citation_style,
            answer_credit=settings.answer_credit,
            background=settings.background_text(),
            memory=ConversationMemory(
                chats,
                tokenizer,
                max_turns=settings.chat_history_turns,
                max_tokens=settings.chat_history_max_tokens,
            ),
            rewriter=QueryRewriter(llm) if settings.query_rewrite and settings.chat_history_turns else None,
            unanswered=(
                UnansweredTracker(unanswered, group_threshold=settings.unanswered_group_threshold)
                if settings.unanswered_tracking
                else None
            ),
        )
    except Exception:
        database.close()
        raise
    return ServiceContainer(
        settings=settings,
        database=database,
        documents=repository,
        rag_service=rag_service,
        uploader=uploader,
        chats=chats,
        unanswered=unanswered,
    )


def _check_embedding_dimension(repository: DocumentRepository, settings: Settings) -> None:
    try:
        dims = repository.get_embedding_dimension()
    except DatabaseError as exc:
        logger.warning("could not verify embedding dimension at startup", extra={"error": exc.message})
        return
    if dims is None:
        logger.warning("document_chunks table not found; run `python -m scripts.migrate`")
    elif dims != settings.embedding_dimensions:
        raise ConfigurationError(
            f"EMBEDDING_DIMENSIONS={settings.embedding_dimensions} does not match "
            f"document_chunks.embedding vector({dims}); run "
            f"`python -m scripts.migrate --set-embedding-dimensions {settings.embedding_dimensions}`"
        )
