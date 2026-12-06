"""Log questions the documents could not answer, grouped by meaning.

The groups show which topics are missing from the PDFs, ordered by how often
they are asked. See ``app/vectorstore/unanswered_repository.py`` for how a
question is assigned to a group.
"""

from __future__ import annotations

from typing import Literal, Protocol
from uuid import UUID

from app.core.exceptions import RAGError
from app.core.logging import get_logger
from app.vectorstore.models import NewUnansweredQuery

logger = get_logger(__name__)

UnansweredReason = Literal["no_relevant_chunks", "llm_not_found"]


class UnansweredLog(Protocol):
    def record(self, query: NewUnansweredQuery, *, threshold: float) -> UUID: ...


class UnansweredTracker:
    def __init__(self, log: UnansweredLog, *, group_threshold: float = 0.8) -> None:
        self._log = log
        self.group_threshold = group_threshold

    def record(self, query: NewUnansweredQuery) -> UUID | None:
        """Store the question; failures are logged, never raised, so the user still gets an answer."""
        if not query.embedding:
            return None
        try:
            group_id = self._log.record(query, threshold=self.group_threshold)
        except RAGError as exc:
            logger.error("could not record unanswered question", extra={"error": exc.message})
            return None
        logger.info("unanswered question recorded", extra={"reason": query.reason, "group_id": str(group_id)})
        return group_id
