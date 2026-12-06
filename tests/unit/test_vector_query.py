"""POST /api/v1/rag/query-by-vector: a question with a caller-supplied embedding."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.application import create_app
from app.container import ServiceContainer
from app.core.exceptions import QueryVectorError
from app.embeddings.embedding_service import EmbeddingService, EmbeddingSpec
from app.ingestion.chunker import TextChunker
from app.ingestion.pipeline import IngestionPipeline
from app.llm.prompts import NOT_FOUND_ANSWER
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.retriever import Retriever
from app.services.conversation import ConversationMemory, QueryRewriter
from app.services.rag_service import RAGService
from app.services.unanswered import UnansweredTracker
from app.vectorstore.models import NewChunk, NewDocument, SearchFilters
from tests.conftest import NO_WAIT
from tests.helpers import (
    FakeEmbeddingProvider,
    FakeHealth,
    FakeLLM,
    InMemoryChatStore,
    InMemoryRepository,
    InMemoryUnansweredLog,
    WhitespaceTokenizer,
    bag_of_words_vector,
    make_pdf,
)

DIMS = 512
MODEL = "fake-embedding"
REFUND = "Customers can request a refund within 30 days of purchase. Refunds are processed in 5 business days."
SHIPPING = "Standard shipping takes three to five days."
SPEC = EmbeddingSpec(provider="fake", model=MODEL, dimensions=DIMS)


def document(name: str, digest: str, *, model: str = MODEL, provider: str | None = "fake") -> NewDocument:
    return NewDocument(
        filename=name, file_hash=digest * 64, file_size=10, total_pages=1, embedding_model=model,
        chunk_size=800, chunk_overlap=150, embedding_provider=provider,
    )


def chunk(index: int, text: str) -> NewChunk:
    return NewChunk(index, text, index + 1, index + 1, len(text.split()), bag_of_words_vector(text, DIMS))


def build(*, answer: str = "Refunds take 5 business days [1].") -> SimpleNamespace:
    repo = InMemoryRepository()
    repo.insert_document(document("policy.pdf", "a"), [chunk(0, REFUND), chunk(1, SHIPPING)])
    provider = FakeEmbeddingProvider(dims=DIMS, model=MODEL)
    llm, rewrite_llm = FakeLLM(answer=answer), FakeLLM(answer="unused")
    store, log = InMemoryChatStore(), InMemoryUnansweredLog()
    service = RAGService(
        retriever=Retriever(
            embedding_service=EmbeddingService(provider, dimensions=DIMS, retry_policy=NO_WAIT, query_prefix="search_query: "),
            searcher=repo,
            similarity_threshold=0.3,
        ),
        context_builder=ContextBuilder(WhitespaceTokenizer(), max_tokens=2000),
        llm=llm,
        memory=ConversationMemory(store, WhitespaceTokenizer()),
        rewriter=QueryRewriter(rewrite_llm),
        unanswered=UnansweredTracker(log),
    )
    return SimpleNamespace(service=service, repo=repo, provider=provider, llm=llm, rewrite_llm=rewrite_llm, store=store, log=log)


def refund_vector() -> list[float]:
    return bag_of_words_vector("refund within 30 days processed business days", DIMS)


# --------------------------------------------------------------------------
# Service
# --------------------------------------------------------------------------


def test_answers_with_the_given_vector_without_embedding() -> None:
    env = build()
    result = env.service.answer_with_vector("How long do refunds take?", refund_vector(), SPEC)

    assert env.provider.calls == []  # no embedding request
    assert result.answered and result.sources[0].content == REFUND
    assert result.retrieval_query == "How long do refunds take?"
    assert "<question>\nHow long do refunds take?\n</question>" in env.llm.prompts[0][1]


def test_only_chunks_from_the_same_model_and_provider_are_compared() -> None:
    env = build()
    # Same text and vectors, but stored by another model / provider: must never match.
    env.repo.insert_document(document("old-model.pdf", "b", model="other-model"), [chunk(0, REFUND + " Old.")])
    env.repo.insert_document(document("other-provider.pdf", "c", provider="openai"), [chunk(0, REFUND + " Other.")])
    result = env.service.answer_with_vector("refunds?", refund_vector(), SPEC)
    assert {s.filename for s in result.sources} == {"policy.pdf"}


def test_user_filters_are_kept_alongside_the_embedding_filter() -> None:
    env = build()
    env.repo.insert_document(document("other.pdf", "d"), [chunk(0, REFUND + " Copy.")])
    result = env.service.answer_with_vector(
        "refunds?", refund_vector(), SPEC, filters=SearchFilters(filenames=("other.pdf",))
    )
    assert {s.filename for s in result.sources} == {"other.pdf"}


def test_follow_ups_use_history_but_are_not_rewritten() -> None:
    env = build()
    first = env.service.answer_with_vector("Can I get a refund?", refund_vector(), SPEC)
    second = env.service.answer_with_vector("How long does it take?", refund_vector(), SPEC, session_id=first.session_id)

    assert env.rewrite_llm.prompts == []  # the caller's vector is used as given
    assert second.retrieval_query == "How long does it take?"
    assert "User: Can I get a refund?" in env.llm.prompts[-1][1]
    assert len(env.store.sessions[first.session_id]) == 2


def test_unanswered_question_is_logged_with_the_callers_vector() -> None:
    env = build()
    vector = bag_of_words_vector("zebra migration patterns", DIMS)
    result = env.service.answer_with_vector("zebras?", vector, SPEC)
    assert not result.answered and result.answer == NOT_FOUND_ANSWER
    [(query, stored)] = env.log.queries
    assert stored == vector and query.reason == "no_relevant_chunks"


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (EmbeddingSpec("openai", MODEL, DIMS), "different embedding configuration"),
        (EmbeddingSpec("fake", "text-embedding-3-small", DIMS), "different embedding configuration"),
        (EmbeddingSpec("fake", MODEL, 256), "different embedding configuration"),
    ],
)
def test_mismatched_embedding_config_is_rejected(spec: EmbeddingSpec, message: str) -> None:
    env = build()
    with pytest.raises(QueryVectorError, match=message) as exc_info:
        env.service.answer_with_vector("q", [0.1] * spec.dimensions, spec)
    details = exc_info.value.details
    assert details["expected"] == {"provider": "fake", "model": MODEL, "dimensions": DIMS}
    assert details["query_prefix"] == "search_query: "
    assert env.llm.prompts == [] and env.store.sessions == {}


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        ([0.1] * 10, "has 10 dimensions"),
        ([float("nan")] + [0.1] * (DIMS - 1), "NaN or infinite"),
        ([float("inf")] + [0.1] * (DIMS - 1), "NaN or infinite"),
        ([0.0] * DIMS, "all zeros"),
    ],
)
def test_malformed_vectors_are_rejected(vector: list[float], message: str) -> None:
    env = build()
    with pytest.raises(QueryVectorError, match=message):
        env.service.answer_with_vector("q", vector, SPEC)


def test_provider_name_comparison_ignores_case_and_whitespace() -> None:
    env = build()
    result = env.service.answer_with_vector("refunds?", refund_vector(), EmbeddingSpec(" FAKE ", MODEL, DIMS))
    assert result.answered


# --------------------------------------------------------------------------
# Ingestion records embedding details on every chunk
# --------------------------------------------------------------------------


def test_ingestion_records_the_embedding_provider(tmp_path: Path) -> None:
    make_pdf(tmp_path / "policy.pdf", [REFUND])
    repo = InMemoryRepository()
    provider = FakeEmbeddingProvider(dims=64)
    IngestionPipeline(
        repository=repo,
        embedding_service=EmbeddingService(provider, dimensions=64, retry_policy=NO_WAIT),
        chunker=TextChunker(WhitespaceTokenizer(), chunk_size=60, chunk_overlap=10),
        pdf_directory=tmp_path,
        embedding_model="fake-embedding",
        max_pdf_size_bytes=10 * 1024 * 1024,
    ).run()
    doc = repo.by_filename("policy.pdf")
    assert doc is not None and repo.providers[doc.id] == "fake" and doc.embedding_model == "fake-embedding"


# --------------------------------------------------------------------------
# HTTP API
# --------------------------------------------------------------------------


@pytest.fixture
def api(make_settings):
    env = build()
    settings = make_settings(
        embedding_provider="ollama", embedding_model=MODEL, embedding_dimensions=DIMS,
        embedding_query_prefix="search_query: ",
    )
    container = ServiceContainer(
        settings=settings, database=FakeHealth(), documents=env.repo, rag_service=env.service,
        chats=env.store, unanswered=env.log,
    )
    app = create_app(settings, container_factory=lambda _: container, configure_logs=False)
    with TestClient(app) as client:
        yield client, env


def body(**overrides) -> dict:
    values = {
        "question": "How long do refunds take?",
        "query_vector": refund_vector(),
        "embedding_provider": "fake",
        "embedding_model": MODEL,
        "embedding_dimensions": DIMS,
    }
    values.update(overrides)
    return values


def test_api_query_by_vector_returns_the_query_response_shape(api) -> None:
    client, env = api
    resp = client.post("/api/v1/rag/query-by-vector", json=body(top_k=2))
    assert resp.status_code == 200
    data = resp.json()
    assert set(data) == {
        "success", "session_id", "question", "retrieval_query", "answered", "answer", "sources", "model", "provider", "usage"
    }
    assert data["answered"] is True and data["sources"][0]["document"] == "policy.pdf"
    assert data["sources"][0]["id"] == 1
    assert env.provider.calls == []

    follow_up = client.post("/api/v1/rag/query-by-vector", json=body(question="And exchanges?", session_id=data["session_id"]))
    assert follow_up.json()["session_id"] == data["session_id"]


def test_api_rejects_a_model_mismatch_with_the_expected_config(api) -> None:
    client, _ = api
    resp = client.post("/api/v1/rag/query-by-vector", json=body(embedding_model="text-embedding-3-large"))
    assert resp.status_code == 422
    error = resp.json()["error"]
    assert error["code"] == "invalid_query_vector"
    assert error["details"]["expected"] == {"provider": "fake", "model": MODEL, "dimensions": DIMS}
    assert error["details"]["received"]["model"] == "text-embedding-3-large"


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"embedding_dimensions": 3}, ""),               # length != embedding_dimensions
        ({"query_vector": [0.0] * DIMS}, ""),             # all zeros
        ({"query_vector": []}, "query_vector"),
        ({"query_vector": "not a list"}, "query_vector"),
        ({"embedding_model": ""}, "embedding_model"),
        ({"embedding_dimensions": 0}, "embedding_dimensions"),
        ({"question": ""}, "question"),
    ],
)
def test_api_validates_the_request(api, overrides: dict, field: str) -> None:
    client, _ = api
    resp = client.post("/api/v1/rag/query-by-vector", json=body(**overrides))
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "validation_error"
    assert any(d["field"] == field for d in resp.json()["error"]["details"])


def test_api_rejects_missing_embedding_details(api) -> None:
    client, _ = api
    payload = body()
    del payload["embedding_provider"]
    assert client.post("/api/v1/rag/query-by-vector", json=payload).status_code == 422


def test_api_rejects_nan(api) -> None:
    client, _ = api
    raw = json.dumps(body(query_vector=[float("nan")] + [0.1] * (DIMS - 1)))  # Python emits NaN literally
    resp = client.post("/api/v1/rag/query-by-vector", content=raw, headers={"Content-Type": "application/json"})
    assert resp.status_code == 422


def test_api_embedding_config(api) -> None:
    client, _ = api
    assert client.get("/api/v1/embedding").json() == {
        "success": True, "provider": "ollama", "model": MODEL, "dimensions": DIMS, "query_prefix": "search_query: "
    }
