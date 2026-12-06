"""An agent's database: created when missing, then migrated and sized for EMBEDDING_DIMENSIONS."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.vectorstore.migrations import (
    apply_migrations,
    ensure_database,
    match_embedding_dimension,
)


def _dims(url: str) -> int:
    with psycopg.connect(url) as conn:
        row = conn.execute(
            "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
        ).fetchone()
    assert row
    return int(row[0])


@pytest.fixture
def agent_url(database_url: str) -> Iterator[str]:
    name = f"rag_agent_test_{uuid.uuid4().hex[:8]}"
    url = make_conninfo(database_url, dbname=name)
    yield url
    with psycopg.connect(make_conninfo(database_url, dbname="postgres"), autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def test_new_agent_database(agent_url: str) -> None:
    assert ensure_database(agent_url) is True
    assert ensure_database(agent_url) is False  # already there

    apply_migrations(agent_url)
    assert _dims(agent_url) == 1536  # the schema's starting size
    assert match_embedding_dimension(agent_url, 768) is True
    assert _dims(agent_url) == 768
    assert match_embedding_dimension(agent_url, 768) is False


def test_documents_are_never_resized_away(agent_url: str) -> None:
    ensure_database(agent_url)
    apply_migrations(agent_url)
    with psycopg.connect(agent_url) as conn:
        conn.execute(
            "INSERT INTO documents (filename, file_hash, embedding_model, chunk_size, chunk_overlap)"
            " VALUES ('a.pdf', repeat('a', 64), 'm', 800, 150)"
        )
    assert match_embedding_dimension(agent_url, 768) is False
    assert _dims(agent_url) == 1536
