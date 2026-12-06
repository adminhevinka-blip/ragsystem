"""POST /api/v1/documents: upload a PDF, skipping files whose bytes are already indexed."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.application import create_app
from app.container import ServiceContainer
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.chunker import TextChunker
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.retriever import Retriever
from app.services.rag_service import RAGService
from tests.conftest import NO_WAIT
from tests.helpers import FakeEmbeddingProvider, FakeHealth, FakeLLM, InMemoryRepository, WhitespaceTokenizer, make_pdf

DIMS = 64
URL = "/api/v1/documents"


@pytest.fixture
def setup(tmp_path: Path, make_settings):
    repo = InMemoryRepository()
    provider = FakeEmbeddingProvider(dims=DIMS)
    embeddings = EmbeddingService(provider, dimensions=DIMS, retry_policy=NO_WAIT)
    pdf_dir = tmp_path / "dataloads"
    uploader = IngestionPipeline(
        repository=repo,
        embedding_service=embeddings,
        chunker=TextChunker(WhitespaceTokenizer(), chunk_size=60, chunk_overlap=10),
        pdf_directory=pdf_dir,
        embedding_model="fake-embedding",
        max_pdf_size_bytes=1024 * 1024,
    )
    service = RAGService(
        retriever=Retriever(embedding_service=embeddings, searcher=repo, default_top_k=5, similarity_threshold=0.3),
        context_builder=ContextBuilder(WhitespaceTokenizer(), max_tokens=2000),
        llm=FakeLLM(),
    )
    settings = make_settings()
    container = ServiceContainer(settings=settings, database=FakeHealth(), documents=repo, rag_service=service, uploader=uploader)
    client = TestClient(create_app(settings, container_factory=lambda _: container, configure_logs=False))
    with client:
        yield client, repo, provider, pdf_dir, tmp_path


def _pdf_bytes(tmp_path: Path, text: str, name: str = "src.pdf") -> bytes:
    return make_pdf(tmp_path / "src" / name, [text]).read_bytes()


def _upload(client: TestClient, name: str, data: bytes, **params):
    return client.post(URL, files={"file": (name, data, "application/pdf")}, params=params)


def test_new_pdf_is_embedded_and_saved(setup) -> None:
    client, repo, provider, pdf_dir, tmp = setup
    data = _pdf_bytes(tmp, "Solar panels convert sunlight into electricity.")

    resp = _upload(client, "solar.pdf", data)

    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "created"
    assert body["document"]["filename"] == "solar.pdf"
    assert body["chunks_written"] == 1
    assert repo.chunk_texts("solar.pdf")
    assert (pdf_dir / "solar.pdf").read_bytes() == data
    assert provider.calls
    assert not [p for p in pdf_dir.iterdir() if p.name.startswith(".upload-")]


def test_same_bytes_are_not_embedded_again_even_with_a_new_name(setup) -> None:
    client, repo, provider, pdf_dir, tmp = setup
    data = _pdf_bytes(tmp, "Wind turbines generate power from moving air.")
    assert _upload(client, "wind.pdf", data).status_code == 201
    calls = len(provider.calls)

    resp = _upload(client, "wind-copy.pdf", data)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "already_exists"
    assert body["document"]["filename"] == "wind.pdf"
    assert body["chunks_written"] == 0
    assert len(provider.calls) == calls
    assert repo.count_documents() == 1
    assert not (pdf_dir / "wind-copy.pdf").exists()


def test_same_name_different_content_is_a_conflict(setup) -> None:
    client, repo, _, _, tmp = setup
    assert _upload(client, "report.pdf", _pdf_bytes(tmp, "Version one of the report.", "a.pdf")).status_code == 201

    resp = _upload(client, "report.pdf", _pdf_bytes(tmp, "Version two with new findings.", "b.pdf"))

    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "document_exists"
    assert "one" in repo.chunk_texts("report.pdf")[0]


def test_replace_overwrites_same_name(setup) -> None:
    client, repo, _, pdf_dir, tmp = setup
    assert _upload(client, "report.pdf", _pdf_bytes(tmp, "Version one of the report.", "a.pdf")).status_code == 201
    new = _pdf_bytes(tmp, "Version two with new findings.", "b.pdf")

    resp = _upload(client, "report.pdf", new, replace="true")

    assert resp.status_code == 200
    assert resp.json()["status"] == "updated"
    assert repo.count_documents() == 1
    assert "two" in repo.chunk_texts("report.pdf")[0]
    assert (pdf_dir / "report.pdf").read_bytes() == new


def test_unindexed_file_on_disk_with_same_name_is_not_overwritten(setup) -> None:
    client, repo, _, pdf_dir, tmp = setup
    on_disk = make_pdf(pdf_dir / "notes.pdf", ["Local notes not yet ingested."]).read_bytes()

    resp = _upload(client, "notes.pdf", _pdf_bytes(tmp, "Different uploaded notes."))

    assert resp.status_code == 409
    assert (pdf_dir / "notes.pdf").read_bytes() == on_disk
    assert repo.count_documents() == 0


@pytest.mark.parametrize(
    ("name", "data", "status", "code"),
    [
        ("notes.txt", b"%PDF-1.7 fake", 422, "invalid_pdf"),
        (".hidden.pdf", b"%PDF-1.7 fake", 422, "invalid_pdf"),
        ("empty.pdf", b"", 422, "invalid_pdf"),
        ("fake.pdf", b"just some text", 422, "invalid_pdf"),
        ("big.pdf", b"%PDF-" + b"x" * (1024 * 1024), 413, "pdf_too_large"),
    ],
)
def test_invalid_uploads_are_rejected(setup, name, data, status, code) -> None:
    client, repo, provider, pdf_dir, _ = setup

    resp = _upload(client, name, data)

    assert resp.status_code == status
    assert resp.json()["error"]["code"] == code
    assert repo.count_documents() == 0
    assert not provider.calls
    assert not pdf_dir.exists() or not list(pdf_dir.iterdir())


def test_path_components_in_filename_are_stripped(setup) -> None:
    client, _, _, pdf_dir, tmp = setup

    resp = _upload(client, "../../etc/evil.pdf", _pdf_bytes(tmp, "Harmless content."))

    assert resp.status_code == 201
    assert resp.json()["document"]["filename"] == "evil.pdf"
    assert (pdf_dir / "evil.pdf").exists()


def test_missing_file_field_is_422(setup) -> None:
    client, *_ = setup
    assert client.post(URL).status_code == 422
