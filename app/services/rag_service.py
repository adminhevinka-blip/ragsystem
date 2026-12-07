"""Orchestrates retrieval and grounded answer generation.

Per question:

1. Load the session's latest turns (if conversation memory is configured).
2. Rewrite a follow-up into a standalone question, which is what gets embedded.
3. Retrieve chunks. If none are relevant, answer "not found" without the LLM.
4. Generate the answer from the chunks, with the earlier turns for reference.
5. Save the turn, and log the question if the documents could not answer it.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace

from app.core.exceptions import RAGError
from app.core.logging import get_logger
from app.embeddings.embedding_service import EmbeddingSpec
from app.llm.base import LLMProvider
from app.llm.formatting import clean_answer
from app.llm.prompts import (
    AnswerFormat,
    CitationStyle,
    build_system_prompt,
    build_user_prompt,
    is_not_found_answer,
    not_found_answer,
)
from app.retrieval.context_builder import ContextBuilder, neutralise_tags
from app.retrieval.retriever import RetrievalResult, Retriever
from app.services.conversation import ConversationMemory, QueryRewriter, RewriteResult
from app.services.unanswered import UnansweredReason, UnansweredTracker
from app.vectorstore.models import ChatTurn, ChunkSearchResult, NewChatTurn, NewUnansweredQuery, SearchFilters

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    question: str
    answer: str
    sources: list[ChunkSearchResult]
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    context_truncated: bool = False
    session_id: str = ""
    retrieval_query: str = ""   # standalone question used for vector search
    answered: bool = True       # False when the documents did not contain the answer


def new_session_id() -> str:
    return str(uuid.uuid4())


class RAGService:
    def __init__(
        self,
        *,
        retriever: Retriever,
        context_builder: ContextBuilder,
        llm: LLMProvider,
        answer_format: AnswerFormat = "plain",
        citation_style: CitationStyle = "numbered",
        answer_credit: str = "",
        background: str = "",
        memory: ConversationMemory | None = None,
        rewriter: QueryRewriter | None = None,
        unanswered: UnansweredTracker | None = None,
    ) -> None:
        self._retriever = retriever
        self._context_builder = context_builder
        self._llm = llm
        self._answer_format: AnswerFormat = answer_format
        self._citation_style: CitationStyle = citation_style
        self._answer_credit = answer_credit.strip()
        # Fixed facts (BACKGROUND_FILE) sent with every question, next to the retrieved excerpts.
        self._background = neutralise_tags(background.strip())
        self._system_prompt = build_system_prompt(answer_format, citation_style, background=bool(self._background))
        self._memory = memory
        self._rewriter = rewriter
        self._unanswered = unanswered

    @property
    def provider_name(self) -> str:
        return self._llm.name

    @property
    def model_name(self) -> str:
        return self._llm.model

    def answer(
        self,
        question: str,
        *,
        session_id: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        filters: SearchFilters | None = None,
    ) -> RAGAnswer:
        started = time.perf_counter()
        session_id = session_id or new_session_id()
        turns, history = self._history(session_id)

        rewrite = self._rewriter.rewrite(question, history) if self._rewriter else RewriteResult(question)
        retrieval = self._retriever.retrieve(
            rewrite.query, top_k=top_k, similarity_threshold=similarity_threshold, filters=filters
        )
        return self._respond(
            question,
            retrieval,
            session_id=session_id,
            retrieval_query=rewrite.query,
            turns=turns,
            history=history,
            extra_usage=(
                rewrite.response.input_tokens if rewrite.response else 0,
                rewrite.response.output_tokens if rewrite.response else 0,
            ),
            started=started,
        )

    def answer_with_vector(
        self,
        question: str,
        query_vector: Sequence[float],
        embedding: EmbeddingSpec,
        *,
        session_id: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        filters: SearchFilters | None = None,
    ) -> RAGAnswer:
        """Like :meth:`answer`, but search with a vector the caller already embedded.

        ``embedding`` says what produced the vector; it must match the embedding
        service the documents were indexed with (QueryVectorError otherwise).
        The search only compares against chunks stored with that provider and
        model. The vector is used as given, so follow-ups are not rewritten;
        earlier turns still go into the answer prompt.
        """
        started = time.perf_counter()
        vector = self._retriever.check_query_vector(query_vector, embedding)
        expected = self._retriever.embedding_spec
        filters = replace(
            filters or SearchFilters(), embedding_model=expected.model, embedding_provider=expected.provider
        )
        session_id = session_id or new_session_id()
        turns, history = self._history(session_id)
        retrieval = self._retriever.retrieve_by_vector(
            vector, query_text=question, top_k=top_k, similarity_threshold=similarity_threshold, filters=filters
        )
        return self._respond(
            question,
            retrieval,
            session_id=session_id,
            retrieval_query=question,
            turns=turns,
            history=history,
            started=started,
        )

    def _history(self, session_id: str) -> tuple[list[ChatTurn], str]:
        if not self._memory:
            return [], ""
        turns = self._memory.history(session_id)
        return turns, self._memory.format(turns) if turns else ""

    def _respond(
        self,
        question: str,
        retrieval: RetrievalResult,
        *,
        session_id: str,
        retrieval_query: str,
        turns: list[ChatTurn],
        history: str,
        started: float,
        extra_usage: tuple[int, int] = (0, 0),
    ) -> RAGAnswer:
        """Generate the answer from retrieved chunks, then save the turn."""
        extra_in, extra_out = extra_usage

        if not retrieval.chunks and not self._background:
            # Nothing relevant enough: answer "not found" without calling the LLM,
            # which removes any chance of an ungrounded answer. With a background the
            # LLM is still asked, since the background alone may answer the question.
            logger.info("no relevant context; skipping generation", extra={"candidates": retrieval.candidates})
            result = RAGAnswer(
                question=question,
                answer=not_found_answer(self._answer_format),
                sources=[],
                provider=self._llm.name,
                model=self._llm.model,
                input_tokens=extra_in,
                output_tokens=extra_out,
                session_id=session_id,
                retrieval_query=retrieval_query,
                answered=False,
            )
            self._finish(result, retrieval, reason="no_relevant_chunks")
            return self._with_credit(result)

        context = self._context_builder.build(retrieval.chunks)
        response = self._llm.generate(
            system_prompt=self._system_prompt,
            user_prompt=build_user_prompt(
                question, context.text, self._answer_format, history=history, background=self._background
            ),
        )
        answer_text = clean_answer(
            response.text,
            answer_format=self._answer_format,
            citation_style=self._citation_style,
            source_count=len(context.chunks),
        ) or response.text
        answered = not is_not_found_answer(answer_text)

        logger.info(
            "answer generated",
            extra={
                "provider": response.provider,
                "model": response.model,
                "session_id": session_id,
                "history_turns": len(turns),
                "query_rewritten": retrieval_query != question,
                "answered": answered,
                "sources": len(context.chunks),
                "context_tokens": context.token_count,
                "context_truncated": context.truncated,
                "input_tokens": response.input_tokens + extra_in,
                "output_tokens": response.output_tokens + extra_out,
                "stop_reason": response.stop_reason,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        result = RAGAnswer(
            question=question,
            answer=answer_text,
            sources=context.chunks,
            provider=response.provider,
            model=response.model,
            input_tokens=response.input_tokens + extra_in,
            output_tokens=response.output_tokens + extra_out,
            context_truncated=context.truncated,
            session_id=session_id,
            retrieval_query=retrieval_query,
            answered=answered,
        )
        self._finish(result, retrieval, reason="llm_not_found" if retrieval.chunks else "no_relevant_chunks")
        return self._with_credit(result)

    def _with_credit(self, result: RAGAnswer) -> RAGAnswer:
        """Add the configured credit line to the answer the caller gets.

        Called after :meth:`_finish`, so the saved turn (the history the model sees
        on follow-ups) keeps the answer without it.
        """
        if not self._answer_credit:
            return result
        separator = " " if self._answer_format == "spoken" else "\n\n"
        return replace(result, answer=f"{result.answer.rstrip()}{separator}{self._answer_credit}")

    def _finish(self, result: RAGAnswer, retrieval: RetrievalResult, *, reason: UnansweredReason) -> None:
        """Save the turn and log unanswered questions. Best effort: the answer is already made."""
        if self._memory:
            try:
                self._memory.save(
                    result.session_id,
                    NewChatTurn(
                        question=result.question,
                        retrieval_query=result.retrieval_query,
                        answer=result.answer,
                        answered=result.answered,
                        sources=[_source_summary(s) for s in result.sources],
                    ),
                )
            except RAGError as exc:
                logger.error(
                    "could not save chat turn", extra={"session_id": result.session_id, "error": exc.message}
                )
        if self._unanswered and not result.answered:
            self._unanswered.record(
                NewUnansweredQuery(
                    question=result.question,
                    retrieval_query=result.retrieval_query,
                    reason=reason,
                    embedding=retrieval.query_vector,
                    session_id=result.session_id,
                    best_similarity=retrieval.best_similarity,
                )
            )


def _source_summary(chunk: ChunkSearchResult) -> dict[str, object]:
    return {
        "document": chunk.filename,
        "document_id": str(chunk.document_id),
        "page": chunk.page_number,
        "page_end": chunk.page_end,
        "chunk_id": str(chunk.chunk_id),
        "relevance_score": round(chunk.similarity, 4),
    }
