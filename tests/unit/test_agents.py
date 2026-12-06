"""One knowledge base per agent: AGENT_DATABASES, the `agent` of a question and `?agent=`."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.application import create_app
from app.container import ServiceContainer
from app.core.exceptions import AgentNotFoundError
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.loader import discover_pdfs
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.retriever import Retriever
from app.services.rag_service import RAGService
from app.vectorstore.models import DatabaseHealth, NewChunk, NewDocument
from tests.conftest import NO_WAIT
from tests.helpers import (
    FakeEmbeddingProvider,
    FakeHealth,
    FakeLLM,
    InMemoryRepository,
    WhitespaceTokenizer,
    bag_of_words_vector,
    make_pdf,
)

DIMS = 512
DEFAULT_TEXT = "The rental office opens at nine and closes at six on weekdays."
BAMBOO_TEXT = "BambooLoops pricing starts with a free plan and a paid team plan for schools."


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


def test_agent_database_names_and_urls(make_settings) -> None:
    settings = make_settings(
        database_url="postgres://user:secret@localhost:5433/rag?sslmode=disable",
        agent_databases={"bamboo": "rag_bamboo", "irrl": "postgresql+psycopg://other@db:5432/irrl_docs"},
    )
    assert settings.agents == ["bamboo", "irrl"]
    # A database name: same server, user and options as DATABASE_URL.
    assert settings.agent_database_url("bamboo") == "postgresql://user:secret@localhost:5433/rag_bamboo?sslmode=disable"
    # A URL: used as is (normalised).
    assert settings.agent_database_url("irrl") == "postgresql://other@db:5432/irrl_docs"

    bamboo = settings.for_agent("bamboo")
    assert bamboo.database_url.get_secret_value().endswith("/rag_bamboo?sslmode=disable")
    assert bamboo.pdf_directory_path == settings.pdf_directory_path / "bamboo"
    assert bamboo.agents == []
    # The agents' URLs can carry passwords: never shown.
    assert "secret" not in repr(settings)


def test_agent_databases_from_the_environment(make_settings, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_DATABASES", '{"bamboo": "rag_bamboo"}')
    assert make_settings().agents == ["bamboo"]


@pytest.mark.parametrize(
    "agents",
    [{"bad name": "x"}, {"bamboo": "  "}, {"../up": "x"}],
)
def test_invalid_agent_databases(make_settings, agents) -> None:
    with pytest.raises(ValidationError):
        make_settings(agent_databases=agents)


def test_database_name_needs_a_url(make_settings) -> None:
    with pytest.raises(ValidationError):
        make_settings(database_url="host=localhost dbname=rag", agent_databases={"bamboo": "rag_bamboo"})
    # A full URL is fine with any DATABASE_URL.
    make_settings(database_url="host=localhost dbname=rag", agent_databases={"bamboo": "postgresql://h/rag_bamboo"})


# --------------------------------------------------------------------------
# Ingestion: the agents' folders belong to their own databases
# --------------------------------------------------------------------------


def test_discovery_skips_agent_folders(tmp_path: Path) -> None:
    make_pdf(tmp_path / "office.pdf", ["opening hours"])
    make_pdf(tmp_path / "guides" / "setup.pdf", ["setup"])
    make_pdf(tmp_path / "bamboo" / "pricing.pdf", ["pricing"])
    make_pdf(tmp_path / "bamboo.pdf", ["a file, not the folder"])

    found = discover_pdfs(tmp_path, max_size_bytes=10 * 1024 * 1024, skip_dirs=["bamboo"])
    assert sorted(f.filename for f in found.files) == ["bamboo.pdf", "guides/setup.pdf", "office.pdf"]

    agent = discover_pdfs(tmp_path / "bamboo", max_size_bytes=10 * 1024 * 1024)
    assert [f.filename for f in agent.files] == ["pricing.pdf"]


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------


def _repo(filename: str, text: str) -> InMemoryRepository:
    repo = InMemoryRepository()
    repo.insert_document(
        NewDocument(filename=filename, file_hash=filename[0] * 64, file_size=10, total_pages=1, embedding_model="fake", chunk_size=800, chunk_overlap=150),
        [NewChunk(0, text, 1, 1, 12, bag_of_words_vector(text, DIMS))],
    )
    return repo


def _knowledge_base(settings, repo: InMemoryRepository, llm: FakeLLM, health: FakeHealth | None = None) -> ServiceContainer:
    retriever = Retriever(
        embedding_service=EmbeddingService(FakeEmbeddingProvider(dims=DIMS), dimensions=DIMS, retry_policy=NO_WAIT),
        searcher=repo,
        default_top_k=5,
        similarity_threshold=0.3,
    )
    service = RAGService(retriever=retriever, context_builder=ContextBuilder(WhitespaceTokenizer(), max_tokens=2000), llm=llm)
    return ServiceContainer(settings=settings, database=health or FakeHealth(), documents=repo, rag_service=service)


@pytest.fixture
def agents_client(make_settings):
    def factory(bamboo_health: FakeHealth | None = None):
        settings = make_settings(agent_databases={"bamboo": "rag_bamboo"})
        llm = FakeLLM()
        root = _knowledge_base(settings, _repo("office.pdf", DEFAULT_TEXT), llm)
        root.agents["bamboo"] = _knowledge_base(
            settings.for_agent("bamboo"), _repo("pricing.pdf", BAMBOO_TEXT), llm, bamboo_health
        )
        app = create_app(settings, container_factory=lambda _: root, configure_logs=False)
        return TestClient(app), root
    return factory


def _ask(client: TestClient, question: str, **body) -> dict:
    resp = client.post("/api/v1/rag/query", json={"question": question, **body})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_question_uses_the_agents_knowledge_base(agents_client) -> None:
    client, _ = agents_client()
    with client:
        bamboo = _ask(client, "Is the BambooLoops pricing plan free for schools?", agent="bamboo")
        assert bamboo["answered"] and [s["document"] for s in bamboo["sources"]] == ["pricing.pdf"]

        # The default knowledge base doesn't have bamboo's documents, and the other way round.
        default = _ask(client, "Is the BambooLoops pricing plan free for schools?")
        assert not default["answered"] and default["sources"] == []
        office = _ask(client, "When does the rental office open on weekdays?", agent="bamboo")
        assert not office["answered"]


def test_agent_without_a_knowledge_base_uses_the_default(agents_client) -> None:
    client, _ = agents_client()
    with client:
        body = _ask(client, "When does the rental office open on weekdays?", agent="irrl")
    assert body["answered"] and [s["document"] for s in body["sources"]] == ["office.pdf"]


def test_query_rejects_a_malformed_agent(agents_client) -> None:
    client, _ = agents_client()
    with client:
        resp = client.post("/api/v1/rag/query", json={"question": "hi", "agent": "../etc"})
    assert resp.status_code == 422


def test_documents_of_an_agent(agents_client) -> None:
    client, _ = agents_client()
    with client:
        default = client.get("/api/v1/documents").json()
        bamboo = client.get("/api/v1/documents?agent=bamboo").json()
        unknown = client.get("/api/v1/documents?agent=irrl")
    assert [d["filename"] for d in default["documents"]] == ["office.pdf"]
    assert [d["filename"] for d in bamboo["documents"]] == ["pricing.pdf"]
    # Listing or uploading for an agent without a knowledge base is an error, not the default one.
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "agent_not_found"


def test_health_reports_each_agent(agents_client) -> None:
    client, _ = agents_client(FakeHealth(DatabaseHealth(ok=True, latency_ms=1.0, pgvector_version="0.8.0", schema_ready=False)))
    with client:
        resp = client.get("/health")
    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "degraded"  # bamboo's database is not migrated
    assert body["database"]["status"] == "ok" and body["database"]["schema_ready"] is True
    assert body["agents"]["bamboo"]["schema_ready"] is False


def test_container_for_agent_and_close(make_settings) -> None:
    settings = make_settings(agent_databases={"bamboo": "rag_bamboo"})
    root = _knowledge_base(settings, InMemoryRepository(), FakeLLM())
    bamboo = _knowledge_base(settings.for_agent("bamboo"), InMemoryRepository(), FakeLLM())
    root.agents["bamboo"] = bamboo
    assert root.for_agent(None) is root and root.for_agent("bamboo") is bamboo
    assert root.rag_service_for("bamboo") is bamboo.rag_service
    assert root.rag_service_for("irrl") is root.rag_service
    with pytest.raises(AgentNotFoundError):
        root.for_agent("irrl")
    root.close()
    assert root.database.closed and bamboo.database.closed  # type: ignore[attr-defined]
