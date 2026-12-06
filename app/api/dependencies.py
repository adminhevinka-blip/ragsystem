"""FastAPI dependencies resolving services from the application container."""

from __future__ import annotations

from fastapi import Depends, Query, Request

from app.config import AGENT_NAME_PATTERN
from app.container import ChatReader, DocumentReader, DocumentUploader, ServiceContainer, UnansweredReader
from app.core.exceptions import ConfigurationError


def get_root_container(request: Request) -> ServiceContainer:
    """The default knowledge base, with the agents' knowledge bases in ``agents``."""
    return request.app.state.container


def get_container(
    request: Request,
    agent: str | None = Query(
        default=None,
        pattern=AGENT_NAME_PATTERN,
        description="Use this agent's knowledge base (see AGENT_DATABASES). Omit for the default one.",
    ),
) -> ServiceContainer:
    """The knowledge base the request's ``?agent=`` names; 404 for an agent without one."""
    return get_root_container(request).for_agent(agent)


def get_document_reader(container: ServiceContainer = Depends(get_container)) -> DocumentReader:
    return container.documents


def get_document_uploader(container: ServiceContainer = Depends(get_container)) -> DocumentUploader:
    if container.uploader is None:
        raise ConfigurationError("Document uploads are not configured")
    return container.uploader


def get_chat_reader(container: ServiceContainer = Depends(get_container)) -> ChatReader:
    if container.chats is None:
        raise ConfigurationError("Chat sessions are not configured")
    return container.chats


def get_unanswered_reader(container: ServiceContainer = Depends(get_container)) -> UnansweredReader:
    if container.unanswered is None:
        raise ConfigurationError("Unanswered-question tracking is not configured")
    return container.unanswered
