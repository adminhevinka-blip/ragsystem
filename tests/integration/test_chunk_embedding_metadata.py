"""Embedding provider / model / dimensions on document_chunks (run with TEST_DATABASE_URL set)."""

from __future__ import annotations

import shutil
from pathlib import Path
from urllib.parse import quote

import psycopg
import pytest

from app.vectorstore.migrations import MIGRATIONS_DIR, apply_migrations, backfill_chunk_embedding_provider
from app.vectorstore.models import NewChunk, NewDocument, SearchFilters
from app.vectorstore.repository import DocumentRepository

pytestmark = pytest.mark.integration

DIMS = 1536


def unit(i: int) -> list[float]:
    v = [0.0] * DIMS
    v[i] = 1.0
    return v


def doc(name: str, digest: str, *, model: str = "text-embedding-3-small", provider: str | None = "openai") -> NewDocument:
    return NewDocument(
        filename=name, file_hash=digest * 64, file_size=1, total_pages=1, embedding_model=model,
        chunk_size=800, chunk_overlap=150, embedding_provider=provider,
    )


def test_chunks_store_provider_model_and_dimensions(database_url: str, repository: DocumentRepository) -> None:
    repository.insert_document(doc("a.pdf", "a"), [NewChunk(0, "alpha", 1, 1, 1, unit(0))])
    with psycopg.connect(database_url) as conn:
        row = conn.execute("SELECT embedding_provider, embedding_model, embedding_dimensions FROM document_chunks").fetchone()
    assert row == ("openai", "text-embedding-3-small", DIMS)


def test_dimensions_must_match_the_vector(database_url: str, repository: DocumentRepository) -> None:
    repository.insert_document(doc("a.pdf", "a"), [NewChunk(0, "alpha", 1, 1, 1, unit(0))])
    with psycopg.connect(database_url) as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE document_chunks SET embedding_dimensions = 768")
    with psycopg.connect(database_url) as conn, pytest.raises(psycopg.errors.NotNullViolation):
        conn.execute("UPDATE document_chunks SET embedding_model = NULL")


def test_search_filters_on_embedding_model_and_provider(repository: DocumentRepository) -> None:
    repository.insert_document(doc("current.pdf", "a"), [NewChunk(0, "current", 1, 1, 1, unit(0))])
    repository.insert_document(doc("old-model.pdf", "b", model="text-embedding-ada-002"), [NewChunk(0, "old", 1, 1, 1, unit(0))])
    repository.insert_document(doc("ollama.pdf", "c", provider="ollama"), [NewChunk(0, "ollama", 1, 1, 1, unit(0))])
    repository.insert_document(doc("legacy.pdf", "d", provider=None), [NewChunk(0, "legacy", 1, 1, 1, unit(0))])

    assert len(repository.search_similar(unit(0), limit=10)) == 4
    hits = repository.search_similar(
        unit(0), limit=10, filters=SearchFilters(embedding_model="text-embedding-3-small", embedding_provider="openai")
    )
    # NULL provider (stored before providers were recorded) is accepted; other providers/models are not.
    assert sorted(h.content for h in hits) == ["current", "legacy"]


def test_backfill_sets_provider_only_for_the_configured_model(database_url: str, repository: DocumentRepository) -> None:
    repository.insert_document(doc("a.pdf", "a", provider=None), [NewChunk(0, "a", 1, 1, 1, unit(0)), NewChunk(1, "b", 1, 1, 1, unit(1))])
    repository.insert_document(doc("b.pdf", "b", model="nomic", provider=None), [NewChunk(0, "c", 1, 1, 1, unit(2))])

    assert backfill_chunk_embedding_provider(database_url, provider="openai", model="text-embedding-3-small") == 2
    assert backfill_chunk_embedding_provider(database_url, provider="openai", model="text-embedding-3-small") == 0
    with psycopg.connect(database_url) as conn:
        rows = dict(conn.execute("SELECT content, embedding_provider FROM document_chunks").fetchall())
    assert rows == {"a": "openai", "b": "openai", "c": None}


def test_migration_backfills_an_existing_database(database_url: str, tmp_path: Path) -> None:
    """Apply 001-002, insert data the old way, then apply 003 (the upgrade path for a live database)."""
    schema = "upgrade_check"
    url = f"{database_url}{'&' if '?' in database_url else '?'}options={quote(f'-csearch_path={schema},public')}"
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        old = tmp_path / "migrations"
        old.mkdir()
        for name in ("001_initial_schema.sql", "002_chat_and_unanswered.sql"):
            shutil.copy(MIGRATIONS_DIR / name, old / name)
        apply_migrations(url, old)

        vector = "[" + ",".join(str(x) for x in [0.6, 0.8] + [0.0] * (DIMS - 2)) + "]"
        with psycopg.connect(url, autocommit=True) as conn:
            doc_id = conn.execute(
                "INSERT INTO documents (filename, file_hash, embedding_model, chunk_size, chunk_overlap) "
                "VALUES ('legacy.pdf', %s, 'text-embedding-3-small', 800, 150) RETURNING id",
                ["e" * 64],
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO document_chunks (document_id, chunk_index, content, page_number, page_end, token_count, embedding) "
                "VALUES (%s, 0, 'old chunk', 1, 1, 2, %s::vector)",
                [doc_id, vector],
            )

        assert apply_migrations(url) == ["003"]
        with psycopg.connect(url) as conn:
            row = conn.execute(
                "SELECT embedding_provider, embedding_model, embedding_dimensions FROM document_chunks"
            ).fetchone()
        assert row == (None, "text-embedding-3-small", DIMS)
        assert backfill_chunk_embedding_provider(url, provider="openai", model="text-embedding-3-small") == 1
    finally:
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")

