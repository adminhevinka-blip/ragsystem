"""Chat history and unanswered-question grouping against PostgreSQL (run with TEST_DATABASE_URL set)."""

from __future__ import annotations

import math
import uuid

import psycopg
import pytest

from app.vectorstore.chat_repository import ChatRepository
from app.vectorstore.models import NewChatTurn, NewUnansweredQuery
from app.vectorstore.repository import DocumentRepository
from app.vectorstore.unanswered_repository import UnansweredRepository

pytestmark = pytest.mark.integration

DIMS = 1536


def vec(*weights: tuple[int, float], dims: int = DIMS) -> list[float]:
    v = [0.0] * dims
    for i, w in weights:
        v[i] = w
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def unanswered(question: str, embedding: list[float], **kw) -> NewUnansweredQuery:
    return NewUnansweredQuery(question=question, retrieval_query=question, reason=kw.pop("reason", "no_relevant_chunks"), embedding=embedding, **kw)


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------


def test_new_tables_match_the_chunk_embedding_dimension(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        dims = dict(conn.execute(
            """
            SELECT c.relname, a.atttypmod FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
            WHERE (c.relname, a.attname) IN (('document_chunks', 'embedding'),
                                             ('unanswered_query_groups', 'centroid'),
                                             ('unanswered_queries', 'embedding'))
            """
        ).fetchall())
        assert dims == {"document_chunks": DIMS, "unanswered_query_groups": DIMS, "unanswered_queries": DIMS}
        assert conn.execute(
            "SELECT 1 FROM pg_indexes WHERE indexname = 'unanswered_query_groups_centroid_hnsw_idx'"
        ).fetchone()


# --------------------------------------------------------------------------
# Chat history
# --------------------------------------------------------------------------


def test_chat_turns_round_trip(chat_repository: ChatRepository) -> None:
    for i in range(5):
        chat_repository.append_turn(
            "s1",
            NewChatTurn(f"q{i}", f"standalone q{i}", f"a{i}", answered=i != 3, sources=[{"document": "a.pdf", "page": i}]),
        )
    chat_repository.append_turn("s2", NewChatTurn("other", "other", "x", True))

    recent = chat_repository.recent_turns("s1", 3)
    assert [t.question for t in recent] == ["q2", "q3", "q4"]  # latest three, oldest first
    assert recent[1].answered is False and recent[2].sources == [{"document": "a.pdf", "page": 4}]
    assert chat_repository.recent_turns("missing", 3) == []

    assert [t.question for t in chat_repository.list_turns("s1", limit=2, offset=1)] == ["q1", "q2"]
    assert chat_repository.list_turns("missing") is None
    assert chat_repository.count_turns("s1") == 5

    assert chat_repository.delete_session("s1") is True
    assert chat_repository.list_turns("s1") is None and chat_repository.count_turns("s1") == 0
    assert chat_repository.delete_session("s1") is False
    assert chat_repository.count_turns("s2") == 1


def test_session_id_format_is_enforced(chat_repository: ChatRepository) -> None:
    from app.core.exceptions import DatabaseError

    with pytest.raises(DatabaseError):
        chat_repository.append_turn("bad id!", NewChatTurn("q", "q", "a", True))


# --------------------------------------------------------------------------
# Unanswered grouping
# --------------------------------------------------------------------------


def test_similar_questions_join_the_nearest_group(unanswered_repository: UnansweredRepository) -> None:
    repo = unanswered_repository
    refunds_a = vec((0, 1.0), (1, 0.1))
    refunds_b = vec((0, 1.0), (2, 0.2))      # ~0.98 similar to refunds_a
    shipping = vec((5, 1.0))                  # orthogonal

    g1 = repo.record(unanswered("What is the refund window?", refunds_a, session_id="s1"), threshold=0.8)
    g2 = repo.record(unanswered("How long do I have to get a refund?", refunds_b), threshold=0.8)
    g3 = repo.record(unanswered("Do you ship to Canada?", shipping, reason="llm_not_found"), threshold=0.8)
    repo.record(unanswered("What is the refund window?", refunds_a), threshold=0.8)  # exact repeat

    assert g1 == g2 != g3
    groups = repo.list_groups()
    assert [(g.id, g.query_count) for g in groups] == [(g1, 3), (g3, 1)]
    assert groups[0].examples == ["What is the refund window?", "How long do I have to get a refund?"]
    assert groups[1].representative_question == "Do you ship to Canada?"
    assert repo.count_groups() == 2 and repo.count_queries() == 4 and repo.count_queries(group_id=g1) == 3

    members = repo.list_queries(group_id=g1)
    assert len(members) == 3 and {m.group_id for m in members} == {g1}
    assert members[-1].session_id == "s1"
    [shipped] = repo.list_queries(group_id=g3)
    assert shipped.reason == "llm_not_found"


def test_centroid_is_the_member_mean_and_representative_is_closest(unanswered_repository: UnansweredRepository, database) -> None:
    repo = unanswered_repository
    a, b, c = vec((0, 1.0), (1, 0.3)), vec((0, 1.0)), vec((0, 1.0), (2, 0.3))
    group = repo.record(unanswered("edge one", a), threshold=0.5)
    repo.record(unanswered("middle", b), threshold=0.5)
    repo.record(unanswered("edge two", c), threshold=0.5)

    with database.connection() as conn:
        row = conn.execute("SELECT centroid::text AS c FROM unanswered_query_groups WHERE id = %s", [group]).fetchone()
    centroid = [float(x) for x in row["c"].strip("[]").split(",")]
    expected = [(x + y + z) / 3 for x, y, z in zip(a, b, c)]
    assert max(abs(x - y) for x, y in zip(centroid, expected)) < 1e-5
    assert repo.list_groups()[0].representative_question == "middle"


def test_threshold_controls_grouping(unanswered_repository: UnansweredRepository) -> None:
    repo = unanswered_repository
    x, y = vec((0, 1.0)), vec((0, 1.0), (1, 1.0))  # cosine ~0.707
    assert repo.record(unanswered("x", x), threshold=0.9) != repo.record(unanswered("y", y), threshold=0.9)
    assert repo.record(unanswered("y again", y), threshold=0.7) is not None
    assert repo.count_groups() == 2


def test_delete_group_removes_its_questions(unanswered_repository: UnansweredRepository) -> None:
    repo = unanswered_repository
    keep = repo.record(unanswered("keep", vec((0, 1.0))), threshold=0.8)
    drop = repo.record(unanswered("drop", vec((9, 1.0))), threshold=0.8)
    assert repo.delete_group(drop) is True
    assert repo.group_exists(keep) and not repo.group_exists(drop)
    assert [q.question for q in repo.list_queries()] == ["keep"]
    assert repo.delete_group(uuid.uuid4()) is False


def test_resize_clears_embeddings_but_keeps_questions(
    database_url: str, repository: DocumentRepository, unanswered_repository: UnansweredRepository
) -> None:
    from app.vectorstore.migrations import resize_embedding_dimension

    unanswered_repository.record(unanswered("kept question", vec((0, 1.0))), threshold=0.8)
    try:
        resize_embedding_dimension(database_url, 8)
        assert unanswered_repository.count_groups() == 0
        [kept] = unanswered_repository.list_queries()
        assert kept.question == "kept question" and kept.group_id is None
        # New questions use the new dimension.
        unanswered_repository.record(unanswered("small", vec((1, 1.0), dims=8)), threshold=0.8)
        assert unanswered_repository.count_groups() == 1
    finally:
        resize_embedding_dimension(database_url, DIMS)
    with psycopg.connect(database_url) as conn:
        assert conn.execute(
            "SELECT 1 FROM pg_indexes WHERE indexname = 'unanswered_query_groups_centroid_hnsw_idx'"
        ).fetchone()
